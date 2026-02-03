import os, re
import json
from typing import Dict, List

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_milvus import Milvus, BM25BuiltInFunction

load_dotenv("./properties.env")

MILVUS_URI = os.getenv("MILVUS_URI")
COLLECTION_NAME = os.getenv("COMPANY_COLLECTION_NAME")
EMBED_MODEL = os.getenv("EMBED_MODEL")

def resolve_company(query: str, k: int = 5) -> List[Dict]:
    # 连接已存在的 collection
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    vectorstore = Milvus(
        embedding_function=embeddings,
        builtin_function=BM25BuiltInFunction(),
        vector_field=["dense", "sparse"],
        connection_args={"uri": MILVUS_URI},
        collection_name=COLLECTION_NAME,
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": k,
            "ranker_type": "rrf",
            "ranker_params": {"k": 100},
        }
    )
    docs = retriever.invoke(query)

    out = []
    for d in docs:
        md = d.metadata or {}
        report_keys = json.loads(md.get("report_keys_json", "[]"))
        out.append({
            "ticker": md.get("ticker"),
            "company": md.get("company"),
            "report_keys": report_keys,
            "match_text": d.page_content,
        })
    return out

YEAR_RE = re.compile(r"(20\d{2})")
TICKER_RE = re.compile(r"(\d{6})")

def extract_route(query: str):
    q = query or ""
    route = {}

    m = TICKER_RE.search(q)
    if m:
        route["ticker"] = m.group(1)

    m = YEAR_RE.search(q)
    if m:
        route["year"] = m.group(1)
    if "半年" in q:
        route["report_tag"] = "z"
    elif "一季" in q or "1季" in q:
        route["report_tag"] = "1"
    elif "二季" in q or "2季" in q:
        route["report_tag"] = "2"
    elif "三季" in q or "3季" in q:
        route["report_tag"] = "3"
    elif "四季" in q or "4季" in q:
        route["report_tag"] = "4"
    elif "年" in q or m:
        route["report_tag"] = "n"
    # 公司名
    candidates = resolve_company(q)
    for i, c in enumerate(candidates, 1):
        print(f"{i}. {c['company']}({c['ticker']}) keys(sample)={c['report_keys']}")
    for i, c in enumerate(candidates, 1):
        route["ticker"] = c['ticker']
        break

    return route, candidates


def main():
    # quick test
    # for q in ["移动", "中芯", "电信", "中国电信 2021 年报"]:
    for q in ["请总结一下2021年上海浦东发展银行股份有限公司的主营业务与收入结构变化？"]:
        cands = resolve_company(q, k=5)
        print("\n==== query:", q, "====")
        for i, c in enumerate(cands, 1):
            print(f"{i}. {c['company']}({c['ticker']}) keys(sample)={c['report_keys'][:8]}")

if __name__ == "__main__":
    main()