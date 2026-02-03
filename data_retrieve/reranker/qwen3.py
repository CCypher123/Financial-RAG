import os
import requests
from typing import List, Tuple
from langchain_core.documents import Document
from dotenv import load_dotenv

DASHSCOPE_RERANK_URL = "https://dashscope.aliyuncs.com/compatible-api/v1/reranks"
load_dotenv("./properties.env")

def build_rerank_view(doc: Document, query: str, max_chars: int = 1800) -> str:
    md = doc.metadata or {}
    head = " / ".join([str(md.get(k)) for k in ["h2", "h3", "h4"] if md.get(k)])
    prefix = f'[{md.get("chunk_type","text")}] {md.get("source_file","")} p{md.get("page","")} {head}\n'
    text = (doc.page_content or "").strip()

    if len(text) <= max_chars:
        return prefix + text

    half = max_chars // 2
    return prefix + text[:half] + "\n...\n" + text[-(max_chars - half):]

def qwen3_rerank(
    query: str,
    docs: List[Document],
    top_n: int = 10,
    instruct: str = "Given a financial report query, retrieve passages (including tables) that directly answer the query.",
    timeout: int = 60,
) -> List[Document]:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("请先设置环境变量 DASHSCOPE_API_KEY")

    if not docs:
        return []

    doc_texts = [build_rerank_view(d, query) for d in docs]

    payload = {
        "model": "qwen3-rerank",
        "query": query,
        "documents": doc_texts,
        "top_n": min(top_n, len(doc_texts)),
        "instruct": instruct,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    resp = requests.post(DASHSCOPE_RERANK_URL, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    # ✅ 兼容两种返回：OpenAI-compatible 顶层 results，或旧结构 output.results
    results = data.get("results")
    if results is None:
        results = (data.get("output") or {}).get("results")
    if results is None:
        raise RuntimeError(f"Unexpected rerank response shape: keys={list(data.keys())}")

    ranked_docs: List[Document] = []
    for r in results:
        idx = int(r.get("index", -1))
        score = float(r.get("relevance_score", 0.0))
        if idx < 0 or idx >= len(docs):
            continue

        d = docs[idx]
        md = dict(d.metadata or {})
        md["rerank_score"] = score
        ranked_docs.append(Document(page_content=d.page_content, metadata=md))

    return ranked_docs

from typing import List

def dynamic_threshold(scores: List[float]) -> float:
    if not scores:
        return 1.0
    smax = max(scores)
    # 相对阈值 + 最低阈值（你后面用小评测集调参）
    return max(0.35, 0.65 * smax, smax - 0.18)

def filter_by_threshold(ranked_docs: List[Document], final_k: int = 8, min_keep: int = 3) -> List[Document]:
    scores = [float(d.metadata.get("rerank_score", 0.0)) for d in ranked_docs]
    thr = dynamic_threshold(scores)
    kept = [d for d in ranked_docs if float(d.metadata.get("rerank_score", 0.0)) >= thr]
    if len(kept) < min_keep:
        kept = ranked_docs[:min_keep]
    return kept[:final_k]