import time

from langchain_milvus import Milvus, BM25BuiltInFunction
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from dotenv import load_dotenv
import os, json
from data_retrieve.routers import llm_router, auto_router
from data_retrieve.reranker import bge, qwen3
from data_retrieve.utils.save_timing import save_timing

load_dotenv("./properties.env")
MODEL = os.getenv("OPENAI_MODEL")
model = ChatOpenAI(model=MODEL)


MILVUS_URI = os.getenv("MILVUS_URI")
COLLECTION_NAME = os.getenv("REPORTS_COLLECTION_NAME")
EMBED_MODEL = os.getenv("EMBED_MODEL")
NEED_LLM_ROUTER= os.getenv("NEED_LLM_ROUTER").lower() == "true"

def maybe_fix_route(query, route, expr, candidates, llm):
    # 可以改成触发条件：比如缺关键字段 或 检索质量异常
    #need_llm = (not route.get("ticker")) or (not route.get("year")) or (not route.get("report_tag"))
    if not NEED_LLM_ROUTER:
        return route, expr, None

    fix = llm_router.gpt_validate_and_fix_route(
        query=query,
        route=route,
        expr=expr,
        candidates=candidates,
        llm=llm
    )
    print(f"llm_router修改意见：{fix.get('reason')}")
    if not fix.get("needs_fix"):
        return route, expr, fix

    # 用 fix 覆盖 route（只覆盖它给的字段）
    new_route = route
    for k in ("ticker","year","report_tag"):
        if fix.get(k):
            new_route[k] = fix[k]

    new_expr = build_expr(new_route)
    print("llm改 expr =", new_expr)
    return new_route, new_expr, fix


def build_expr(route: dict) -> str:
    parts = []
    if route.get("ticker"):
        parts.append(f'ticker == "{route["ticker"]}"')
    if route.get("year"):
        parts.append(f'year == "{route["year"]}"')
    if route.get("report_tag"):
        parts.append(f'report_tag == "{route["report_tag"]}"')
    return " and ".join(parts)

def retrieve(query:str):

    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    # 连接已存在的 collection
    vectorstore = Milvus(
        embedding_function=embeddings,
        builtin_function=BM25BuiltInFunction(),
        vector_field=["dense", "sparse"],
        connection_args={"uri": MILVUS_URI},
        collection_name=COLLECTION_NAME,
    )
    # 记录各阶段耗时
    timings = {}
    start_time = time.time()
    route, candidates = auto_router.extract_route(query)
    router_end_time = time.time()
    timings["auto_router"] = time.time() - start_time
    print(f"Auto router 耗时: {timings['auto_router']:.2f} 秒")
    expr = build_expr(route)
    print("expr =", expr)
    if NEED_LLM_ROUTER:
        expr = maybe_fix_route(query, route, expr, llm=model, candidates=candidates)[1]
        llm_start = time.time()
        timings["llm_router"] = time.time() - llm_start
        print(f"LLm router 耗时: {['llm_router']:.2f} 秒")
    # expr = 'ticker == "688981" and year == "2021" and report_tag == "n"'
    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": 30,
            "expr": expr if expr else None,
            "ranker_type": "rrf",
            "ranker_params": {"k": 100},
        }
    )
    retrieve_start = time.time()
    # final_docs = vectorstore.similarity_search(
    #     query,
    #     k=10,
    #     expr=expr,
    # )
    final_docs = retriever.invoke(query)
    timings["first_retrieve"] = time.time() - retrieve_start
    print(f"首次检索耗时: {timings['first_retrieve']:.2f} 秒")
    print("初筛出 文档数 =", len(final_docs))
    if False:
        rerank_start = time.time()
        # 2) qwen3 rerank（对 Top-N）
        ranked = qwen3.qwen3_rerank(
            query=query,
            docs=final_docs,
            top_n=30,
            instruct="给定一个财报查询, 检索直接回答该问题的文章与表格",
        )
        final_docs = qwen3.filter_by_threshold(ranked, final_k=10, min_keep=10)
        timings["qwen3_rerank"] = time.time() - rerank_start
        print(f"Qwen3 重排耗时: {timings['qwen3_rerank']:.2f} 秒")
    timings["total"] = sum(timings.values())
    save_timing(query, timings)

    return final_docs

def main() -> None:
    query = "请总结一下2021年中芯的主营业务与收入结构变化？"
    final_docs = retrieve(query)
    print("len(docs) =", len(final_docs))
    for d in final_docs:
        print(d.metadata)
        print(d.page_content, "\n")

if __name__ == '__main__':
    main()