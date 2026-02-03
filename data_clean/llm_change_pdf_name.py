import os
import re
from pathlib import Path
from typing import List, Literal, Optional, Dict, Tuple
from dataclasses import dataclass
from dotenv import load_dotenv
import json, time, hashlib

from pydantic import BaseModel, Field
from datetime import datetime


from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
load_dotenv("../properties.env")
MODEL = os.getenv("OPENAI_MODEL")
model = ChatOpenAI(model=MODEL)

# =========================
# 配置区：PyCharm 直接改这里
# =========================
ROOT_DIR = r"../data/"  # 你的财报根目录（递归扫描）
DRY_RUN = False                    # True=只模拟不改名；False=真正执行改名
MAX_FILES_PER_BATCH = 80          # 单次让 LLM 处理多少文件（太多会超上下文）
SAVE_DATASET = True          # True=追加保存样本；False=不保存
SAVE_ONLY_RENAME = True      # True=只保存 action=rename 的样本；False=rename+skip 都保存
DATASET_PATH = r"../rename_events.jsonl"  # 事件日志
# =========================

PDF_EXT = {".pdf", ".PDF"}

# 目标命名格式： 600000-浦发银行-2000-n.pdf / 600000-浦发银行-2000-z.pdf / 600000-浦发银行-2000-1.pdf
TARGET_RE = re.compile(r"^(?P<code>\d{6})-(?P<name>.+?)-(?P<year>(?:19|20)\d{2})-(?P<suffix>(?:[1-4]|n|z))\.pdf$")

# 报告类型关键词（LLM会用，但我们也做一点校验/提示）
TYPE_HINTS = {
    "annual": ["年报", "年度报告", "annual", "10-k", "10k"],
    "half":   ["半年报", "半年度报告", "中报", "interim"],
    "q1":     ["一季报", "第一季度", "q1", "1q"],
    "q2":     ["二季报", "第二季度", "q2", "2q"],
    "q3":     ["三季报", "第三季度", "q3", "3q"],
    "q4":     ["四季报", "第四季度", "q4", "4q"],
}

CODE_ANYWHERE = re.compile(r"(?<!\d)(\d{6})(?!\d)")
YEAR_ANYWHERE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")

# -------------------------
# Tool层：文件扫描与改名
# -------------------------
@dataclass
class FileInfo:
    path: str
    filename: str
    parent: str
    grandparent: str
    great_grandparent: str



def append_jsonl(records: list, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def tool_scan_pdfs(root_dir: str) -> List[FileInfo]:
    root = Path(root_dir).expanduser().resolve()
    pdfs = sorted([p for p in root.rglob("*") if p.is_file() and p.suffix in PDF_EXT])
    out: List[FileInfo] = []
    for p in pdfs:
        out.append(
            FileInfo(
                path=str(p),
                filename=p.name,
                parent=p.parent.name,
                grandparent=p.parent.parent.name if p.parent.parent else "",
                great_grandparent=p.parent.parent.parent.name if p.parent.parent and p.parent.parent.parent else "",
            )
        )
    return out

def tool_rename_file(old_path: str, new_filename: str, dry_run: bool) -> Dict[str, str]:
    src = Path(old_path)
    if not src.exists():
        return {"status": "MISSING_SOURCE", "from": str(src), "to": "", "reason": "source_not_found"}

    dst = src.with_name(new_filename)

    if dry_run:
        return {"status": "DRY_RUN", "from": str(src), "to": str(dst)}

    if dst.exists() and dst.resolve() != src.resolve():
        return {"status": "CONFLICT", "from": str(src), "to": str(dst), "reason": "target_exists"}

    src.rename(dst)
    return {"status": "RENAMED", "from": str(src), "to": str(dst)}
# -------------------------
# LLM结构化输出
# -------------------------
class RenameItem(BaseModel):
    old_path: str = Field(..., description="原始文件绝对路径")
    action: Literal["rename", "skip"] = Field(..., description="rename=生成新文件名并执行；skip=放弃/需要人工")
    new_filename: Optional[str] = Field(None, description="新文件名（仅文件名，不含路径）")
    reason: Optional[str] = Field(None, description="跳过原因或解析说明（简短）")

class RenamePlan(BaseModel):
    items: List[RenameItem]

# -------------------------
# LangGraph State
# -------------------------
class State(BaseModel):
    files: List[FileInfo] = []
    batch: List[FileInfo] = []
    plan: Optional[RenamePlan] = None
    validated: List[RenameItem] = []
    results: List[Dict[str, str]] = []
    dry_run: bool = True

# -------------------------
# 节点：scan -> plan -> validate -> apply
# -------------------------
def node_scan(state: State) -> State:
    files = tool_scan_pdfs(ROOT_DIR)
    state.files = files
    state.dry_run = DRY_RUN
    return state

def chunk_list(xs: List[FileInfo], n: int) -> List[List[FileInfo]]:
    return [xs[i:i + n] for i in range(0, len(xs), n)]

def node_pick_batch(state: State) -> State:
    # 第一次进入：把所有文件切批处理；这里简化：一次只跑第一批，跑完你再运行下一次
    if not state.files:
        return state
    state.batch = state.files[:MAX_FILES_PER_BATCH]
    return state

def build_llm_prompt(batch: List[FileInfo]) -> str:
    """
    把每个文件的文件名+目录信息给 LLM，要求严格输出结构化 rename/skip。
    """
    examples = """命名规则（必须严格遵守）：
- 季度报：公司代码-公司名称-年份-数字.pdf（数字=1/2/3/4）
- 半年报：公司代码-公司名称-年份-z.pdf
- 年报：公司代码-公司名称-年份-n.pdf

重要约束：
1) new_filename 只能是文件名，不包含路径
2) 必须是 .pdf 结尾
3) 公司代码必须是6位数字
4) 年份必须是19xx或20xx
5) suffix 只能是 1/2/3/4/n/z
6) 不确定就 action=skip，并给 reason（例如缺年份/缺类型/公司名不确定/代码不确定）

解析优先级建议：
- 公司代码：最高优先级：从目录名提取（parent > grandparent > great_grandparent），例如“浦发银行600000”“中芯国际688981”，若目录名无，才从文件名提取
- 公司名称：目录名去掉代码后的部分（如“中芯国际688981” => 中芯国际），禁止使用文件名里的法定全称（如“上海浦东发展银行股份有限公司”），除非目录名没有提供公司名或无法提取简称
- 年份：从文件名中抽取（如“2024年年度报告” => 2024）
- 类型：文件名关键词（年度/年报=>n，半年度/中报=>z，一季/二季/三季/四季=>1/2/3/4）
"""

    lines = []
    for f in batch:
        ctx = f"filename={f.filename} | parent={f.parent} | grandparent={f.grandparent} | great_grandparent={f.great_grandparent} | path={f.path}"
        lines.append(ctx)

    return examples + "\n待处理文件列表：\n" + "\n".join(lines)

def node_plan(state: State) -> State:
    llm = model
    structured = llm.with_structured_output(RenamePlan)

    prompt = build_llm_prompt(state.batch)
    plan = structured.invoke(prompt)
    state.plan = plan
    return state

def validate_item(item: RenameItem) -> Tuple[bool, str]:
    if item.action == "skip":
        return True, "skip_ok"

    if not item.new_filename:
        return False, "missing_new_filename"

    m = TARGET_RE.match(item.new_filename)
    if not m:
        return False, "filename_not_match_target_pattern"

    return True, "ok"


def node_validate(state: State) -> State:
    batch_paths = {f.path for f in state.batch}

    if not state.plan:
        return state

    # 冲突与重复目标检测
    seen_targets = set()
    validated: List[RenameItem] = []
    for it in state.plan.items:
        if it.old_path not in batch_paths:
            validated.append(RenameItem(
                old_path=it.old_path,
                action="skip",
                new_filename=None,
                reason="hallucinated_old_path_not_in_scanned_batch"
            ))
            print(f"wrong_filename:{it.old_path}")
            continue
        ok, msg = validate_item(it)
        if not ok:
            validated.append(RenameItem(
                old_path=it.old_path,
                action="skip",
                new_filename=None,
                reason=f"validate_fail:{msg}"
            ))
            continue

        if it.action == "rename" and it.new_filename:
            # 重复目标名：直接 skip（避免把多个文件改成同名）
            if it.new_filename in seen_targets:
                validated.append(RenameItem(
                    old_path=it.old_path,
                    action="skip",
                    new_filename=None,
                    reason="duplicate_target_in_plan"
                ))
                continue
            seen_targets.add(it.new_filename)

            # 目标已存在：也先 skip（你可以改成自动加后缀，但会破坏你的规范）
            src = Path(it.old_path)
            dst = src.with_name(it.new_filename)
            if dst.exists() and dst.resolve() != src.resolve():
                validated.append(RenameItem(
                    old_path=it.old_path,
                    action="skip",
                    new_filename=None,
                    reason="target_exists_conflict"
                ))
                continue

        validated.append(it)

    state.validated = validated
    return state

def node_apply(state: State) -> State:
    results: List[Dict[str, str]] = []
    dataset_rows = []

    # 统一 instruction（训练时保持稳定）
    instruction = (
        "根据给定的文件路径与目录上下文，生成统一命名的新文件名（仅文件名）或输出 SKIP。"
        "命名规则：季度=代码-公司-年份-1/2/3/4.pdf；半年=代码-公司-年份-z.pdf；年报=代码-公司-年份-n.pdf。"
        "约束：代码6位数字；年份19xx/20xx；suffix只能是1/2/3/4/n/z；不确定就SKIP并给原因。"
    )

    # 建一个 old_path -> (filename,parent,grandparent,...) 的映射，方便写 input
    ctx_map = {}
    for f in state.batch:
        ctx_map[f.path] = (
            f"filename={f.filename} | parent={f.parent} | grandparent={f.grandparent} "
            f"| great_grandparent={f.great_grandparent} | path={f.path}"
        )

    for it in state.validated:
        # 1) 生成审计/执行结果
        if it.action == "skip":
            results.append({
                "status": "SKIP",
                "from": it.old_path,
                "to": "",
                "reason": it.reason or ""
            })
        else:
            res = tool_rename_file(it.old_path, it.new_filename, state.dry_run)
            results.append(res)

        # 2) 生成训练样本（可开关）
        if "SAVE_DATASET" in globals() and SAVE_DATASET:
            if SAVE_ONLY_RENAME and it.action != "rename":
                continue

            inp = ctx_map.get(it.old_path, f"path={it.old_path}")
            if it.action == "rename" and it.new_filename:
                out = it.new_filename
            else:
                out = f"SKIP: {it.reason or 'unknown'}"

            dataset_rows.append({
                "instruction": instruction,
                "input": inp,
                "output": out,
                # 可选：额外信息，方便你之后清洗/筛选（不影响 Alpaca 训练）
                "meta": {
                    "dry_run": state.dry_run,
                    "ts": datetime.now().isoformat(timespec="seconds"),
                }
            })

    state.results = results

    # 落盘：追加写入 JSONL
    if "SAVE_DATASET" in globals() and SAVE_DATASET and dataset_rows:
        append_jsonl(dataset_rows, DATASET_PATH)

    return state

# -------------------------
# 构图 & 运行
# -------------------------
def build_graph():
    g = StateGraph(State)
    g.add_node("scan", node_scan)
    g.add_node("pick_batch", node_pick_batch)
    g.add_node("plan", node_plan)
    g.add_node("validate", node_validate)
    g.add_node("apply", node_apply)

    g.set_entry_point("scan")
    g.add_edge("scan", "pick_batch")
    g.add_edge("pick_batch", "plan")
    g.add_edge("plan", "validate")
    g.add_edge("validate", "apply")
    g.add_edge("apply", END)
    return g.compile()

def pretty_print_results(results: List[Dict[str, str]], limit: int = 200):
    print("\n========== RENAME RESULTS ==========")
    shown = 0
    for r in results:
        if shown >= limit:
            print(f"... (truncated, limit={limit})")
            break
        status = r.get("status", "")
        frm = r.get("from", "")
        to = r.get("to", "")
        reason = r.get("reason", "")
        if status in ("RENAMED", "DRY_RUN"):
            print(f"[{status}] {Path(frm).name} -> {Path(to).name}")
        elif status == "SKIP":
            print(f"[SKIP] {Path(frm).name}  reason={reason}")
        else:
            print(f"[{status}] from={frm} to={to} reason={reason}")
        shown += 1
    print("====================================\n")

def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("请先设置环境变量 OPENAI_API_KEY")

    graph = build_graph()
    init_state = State()
    out = graph.invoke(init_state)

    # out 是 dict（LangGraph 输出），转回 State 取 results
    results = out.get("results", [])
    print(f"ROOT_DIR={ROOT_DIR}")
    print(f"DRY_RUN={DRY_RUN}")
    print(f"FILES_SCANNED={len(out.get('files', []))}  BATCH={len(out.get('batch', []))}")
    pretty_print_results(results)

if __name__ == "__main__":
    main()