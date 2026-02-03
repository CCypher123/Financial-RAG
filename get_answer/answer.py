from typing import List, Dict, Any, Tuple
import os
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from data_retrieve import retriever
load_dotenv("./properties.env")
MODEL = os.getenv("OPENAI_MODEL")
model = ChatOpenAI(model=MODEL)

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是金融财报问答助手。你必须严格基于提供的证据回答，不要编造。\n"
     "输出要求：\n"
     "1) 先给出简洁结论（3-6条要点）\n"
     "2) 如问题涉及结构/变化，请按“业务/产品维度”或“时间维度”组织\n"
     "3) 每条要点末尾用引用标注来源，如 [1] 或 [2][3]\n"
     "4) 若证据不足，明确说“证据不足”，并指出缺什么信息。\n"
     "5) 不要输出与问题无关的内容。"),
    ("human",
     "问题：{query}\n\n"
     "证据（每段都有编号）：\n"
     "{context}\n\n"
     "请基于证据回答。")
])

def docs_to_context(docs: List[Document], max_chars_each: int = 4000) -> Tuple[str, List[Dict[str, Any]]]:
    """
    把 docs 拼成可喂给 LLM 的 context，并返回引用表（用于你自己展示/调试）。
    """
    parts = []
    cite_table = []
    for i, d in enumerate(docs, 1):
        md = d.metadata or {}
        txt = (d.page_content or "").strip()
        if len(txt) > max_chars_each:
            txt = txt[:max_chars_each] + "…"
        parts.append(
            f"[{i}] source={md.get('source_file','')} page={md.get('page','')} "
            f"type={md.get('chunk_type','text')} "
            f"h2={md.get('h2','')} h3={md.get('h3','')}\n"
            f"{txt}\n"
        )
        cite_table.append({
            "idx": i,
            "source_file": md.get("source_file"),
            "page": md.get("page"),
            "chunk_type": md.get("chunk_type"),
            "h2": md.get("h2"),
            "h3": md.get("h3"),
            "rerank_score": md.get("rerank_score"),
        })
    return "\n".join(parts), cite_table


def generate_answer(query: str, docs: List[Document], llm: ChatOpenAI) -> Dict[str, Any]:
    context, cite_table = docs_to_context(docs)
    msg = ANSWER_PROMPT.format_messages(query=query, context=context)
    resp = llm.invoke(msg)

    return {
        "answer": resp.content,
        "citations": cite_table,
        "used_docs": docs,   # 方便你要输出原文片段
    }

if __name__ == '__main__':
    query = "请总结一下2021年中芯的主营业务与收入结构变化？"
    docs = retriever.retrieve(query)
    print(generate_answer(query,docs,model))