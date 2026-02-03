from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

from data_retrieve import retriever

load_dotenv("./properties.env")
MODEL = os.getenv("OPENAI_MODEL_BIG")
model = ChatOpenAI(model=MODEL)
import os
import json
from datetime import datetime
from typing import List, Dict, Any
from langchain_core.documents import Document
from data_retrieve.retriever import *

def doc_to_small_dict(d: Document, rank: int, text_len: int = 220) -> Dict[str, Any]:
    md = d.metadata or {}
    return {
        "rank": rank,
        "chunk_id": md.get("chunk_id"),
        "page": md.get("page"),
        "page_idx": md.get("page_idx"),
        "chunk_type": md.get("chunk_type"),
        "source_file": md.get("source_file"),
        "h1": md.get("h1"),
        "h2": md.get("h2"),
        "h3": md.get("h3"),
        "h4": md.get("h4"),
        "rerank_score": md.get("rerank_score"),
        "text_head": (d.page_content or "").strip().replace("\n", " ")[:text_len],
    }

def append_jsonl(path: str, record: Dict[str, Any]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

class JudgeResult(BaseModel):
    hit5: bool
    hit10: bool
    first_hit_rank: Optional[int] = Field(default=None, ge=1, le=10)
    evidence_ranks: List[int] = []
    notes: str = ""

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是财报RAG评估器。你将看到一个query以及该query检索得到的TopK候选片段。\n"
     "任务：判断TopK中是否存在能够直接支持回答query的“证据片段”。\n"
     "规则：\n"
     "1) 证据必须包含回答核心点所需的事实/数据/结论（表格也算证据），且只有能直接支撑回答的片段才算证据（不是泛相关）！\n"
     "2) 页眉页脚、目录、纯标题、勾选框(如□是√否)、格式碎片不算证据。\n"
     "3) 输出 JSON：hit5(top5是否出现答案，true/false)、hit10(top10是否出现答案，true/false)，first_hit_rank(若hit为false则为null)、evidence_ranks（哪些“位置”被判定为证据，数组）、notes。"
     "4) 输出的 evidence_ranks 必须是升序列表。\n"),
    ("human",
     "Top10 candidates:\n{cands}\n query:\n{query}\n\n"
     )
])

def pack_topk(docs: List[Document], max_chars_each: int = 450) -> str:
    lines = []
    for i, d in enumerate(docs, 1):
        md = d.metadata or {}
        head = " / ".join([str(md.get(k)) for k in ["h2","h3","h4"] if md.get(k)])
        prefix = f"[rank {i}] type={md.get('chunk_type')} p{md.get('page')} {head}\n"
        txt = (d.page_content or "").strip().replace("\n", " ")
        if len(txt) > max_chars_each:
            txt = txt[:max_chars_each] + "…"
        lines.append(prefix + txt)
    return "\n\n".join(lines)

def llm_judge_hit(query: str, docs_topk: List[Document], model) -> JudgeResult:
    model = model.with_structured_output(JudgeResult)
    cands = pack_topk(docs_topk)
    return model.invoke(JUDGE_PROMPT.format_messages(query=query,cands=cands))

def eval_one_query(
    query_id: str,
    query: str,
    question_type: str,
    method_name: str,
    k: int,
    out_jsonl: str,
    judge_fn=None,   # 不想用LLM判卷就传 None
):
    docs = retriever.retrieve(query)[:k]

    judge = None
    if judge_fn is not None:
        judge_res = judge_fn(query, docs, model)
        judge = {
            "hit5": bool(judge_res.hit5),
            "hit10": bool(judge_res.hit10),
            "first_hit_rank": judge_res.first_hit_rank,
            "evidence_ranks": list(judge_res.evidence_ranks),
            "notes": judge_res.notes,
        }

    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "id": query_id,
        "query": query,
        "question_type": question_type,
        "method": method_name,
        "k": k,
        "judge": judge,
        "topk": [doc_to_small_dict(d, i+1) for i, d in enumerate(docs)],
    }
    append_jsonl(out_jsonl, record)
    return record

if __name__ == '__main__':
    OUT = "eval/eval_results.jsonl"

    path = "eval/queries.jsonl"

    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    for x in items:

        # 例：先评估 dense only
        eval_one_query(
            query_id=x["id"],
            query=x["query"],
            question_type=x["question_type"],
            method_name="hybrid_only",
            k=10,
            out_jsonl=OUT,
            judge_fn=llm_judge_hit,  # 想人工判卷就传 None
        )
    print("saved to", OUT)