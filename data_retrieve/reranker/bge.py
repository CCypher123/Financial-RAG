from sentence_transformers import CrossEncoder

BGE_RERANK = "BAAI/bge-reranker-base"   # 轻量好跑；想更强可试 large

def rerank(query: str, docs, final_k=8):
    reranker = CrossEncoder(BGE_RERANK, device="mps")  # 不稳就用 "cpu"
    pairs = [(query, d.page_content) for d in docs]  # 截断提速
    scores = reranker.predict(pairs)
    ranked = sorted(zip(docs, scores), key=lambda x: float(x[1]), reverse=True)
    out = []
    for d, s in ranked[:final_k]:
        md = dict(d.metadata or {})
        md["rerank_score"] = float(s)
        out.append(type(d)(page_content=d.page_content, metadata=md))
    return out

# query = "请总结一下2021年中芯国际的主营业务与收入结构变化？"
# base = retriever.invoke(query)[:30]
# final_docs = rerank(query, base, reranker, final_k=8)