import pathlib
import shutil
from pathlib import Path


# ========== 你可以按需改这里 ==========
DATA_DIR_NAME = "./data"
OUT_DIR_NAME = "./data_json"

# MinerU 根目录：macOS 用户目录下的 MinerU
MINERU_DIR = Path.home() / "MinerU"

# MinerU 产物目录里，用来筛选 JSON 的关键词
JSON_NAME_KEYWORD = "content_list"
V2_KEYWORD = "v2"
# ====================================


def find_unique_folder_by_stem(mineru_root: Path, pdf_stem: str) -> Path | None:
    """在 MinerU 根目录下，找“目录名包含 pdf_stem”的唯一目录"""
    if not mineru_root.exists():
        raise RuntimeError(f"MinerU 目录不存在：{mineru_root}")

    hits = []
    # 只找一级/多级都行：这里用 rglob 更稳（避免 MinerU 里面层级不同）
    for p in mineru_root.rglob("*"):
        if p.is_dir() and pdf_stem in p.name:
            hits.append(p)

    if len(hits) == 0:
        return None
    if len(hits) > 1:
        # 有多个命中就不敢乱选
        print(f"[WARN] MinerU 目录命中多个（{len(hits)}）：stem={pdf_stem}")
        for x in hits[:10]:
            print("   -", x)
        return None

    return hits[0]


def find_unique_content_list_json(folder: Path, pdf_stem: str) -> Path | None:
    """在指定目录里找唯一 JSON：文件名包含 pdf_stem 且包含 content_list 且 .json"""
    hits = []
    for p in folder.rglob("*.json"):
        name = p.name
        if (V2_KEYWORD not in name) and (JSON_NAME_KEYWORD in name):
            hits.append(p)

    if len(hits) == 0:
        return None
    if len(hits) > 1:
        print(f"[WARN] content_list json 命中多个（{len(hits)}）：folder={folder} stem={pdf_stem}")
        for x in hits[:10]:
            print("   -", x)
        return None

    return hits[0]


def copy_json_for_pdf(pdf_path: Path, repo_root: Path, out_root: Path) -> bool:
    """
    为单个 PDF：
    - 找到 MinerU 对应目录
    - 找到 content_list json
    - 复制到 data_json/<子目录> 下并改名为 <pdf_stem>.json
    """
    pdf_stem = pdf_path.stem  # 601728-中国电信-2021-n
    rel_parent = pdf_path.parent.relative_to(repo_root / DATA_DIR_NAME)  # 中国电信601728/...
    out_dir = out_root / rel_parent
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{pdf_stem}.json"

    mineru_folder = find_unique_folder_by_stem(MINERU_DIR, pdf_stem)
    if mineru_folder is None:
        print(f"[MISS] 找不到唯一 MinerU 文件夹：{pdf_stem}  (pdf={pdf_path})")
        return False

    src_json = find_unique_content_list_json(mineru_folder, pdf_stem)
    if src_json is None:
        print(f"[MISS] 找不到唯一 content_list json：{pdf_stem}  (mineru={mineru_folder})")
        return False

    # 复制（保留时间戳等元信息）
    shutil.copy2(src_json, out_path)
    print(f"[OK] {pdf_stem}  ->  {out_path}")
    return True


def main():
    repo_root = Path.cwd()  # ✅ 使用当前工作目录（项目根目录）
    data_root = repo_root / DATA_DIR_NAME  # ✅ 绝对路径
    out_root = repo_root / OUT_DIR_NAME  # ✅ 绝对路径
    if not data_root.exists():
        raise RuntimeError(f"data 目录不存在：{data_root}")

    out_root.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(data_root.rglob("*.pdf"))
    if not pdf_files:
        print(f"[INFO] 未找到 pdf：{data_root}")
        return

    ok = 0
    fail = 0
    for pdf in pdf_files:
        try:
            if copy_json_for_pdf(pdf, repo_root, out_root):
                ok += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
            print(f"[ERROR] 处理失败：{pdf} -> {e}")

    print("\n===== DONE =====")
    print("total pdf:", len(pdf_files))
    print("success:", ok)
    print("failed:", fail)
    print("output:", out_root)


if __name__ == "__main__":
    main()