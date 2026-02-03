"""
将 MinerU JSON 文件解析并插入 Milvus 向量数据库
"""
import os
import re
import json
import glob
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_milvus import Milvus, BM25BuiltInFunction

from data_insert.utils import heading_utils, table_utils, title_utils

load_dotenv("./properties.env")

DATA_DIR = os.getenv("REPORTS_DATA_DIR")
MILVUS_URI = os.getenv("MILVUS_URI")
COLLECTION_NAME = os.getenv("REPORTS_COLLECTION_NAME")
DROP_OLD = os.getenv("REPORTS_DROP_OLD")
EMBED_MODEL = os.getenv("EMBED_MODEL")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP"))
TEXT_BUFFER_TARGET = int(os.getenv("TEXT_BUFFER_TARGET"))


def parse_report_info(file_path: str) -> Dict[str, str]:
    """
    文件名解析
    :param file_path:
    :return:
    """
    base = os.path.splitext(os.path.basename(file_path))[0]
    m = re.match(
        r"^(?P<ticker>\d{6})[-_](?P<company>.+?)[-_](?P<year>20\d{2})[-_](?P<tag>[nzNZ1234])$",
        base,
    )
    if not m:
        return {
            "ticker": "UNKNOWN",
            "company": "UNKNOWN",
            "year": "UNKNOWN",
            "report_tag": "UNKNOWN",
            "report_type": "UNKNOWN",
        }

    tag = m.group("tag").lower()
    type_map = {"n": "年报", "z": "半年报", "1": "一季报", "2": "二季报", "3": "三季报", "4": "四季报"}
    return {
        "ticker": m.group("ticker"),
        "company": m.group("company").strip(),
        "year": m.group("year"),
        "report_tag": tag,
        "report_type": type_map.get(tag, "UNKNOWN"),
    }


def sort_blocks(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    def key(b: Dict[str, Any]):
        page = b.get("page_idx", 0)
        bbox = b.get("bbox") or [0, 0, 0, 0]
        x1, y1 = bbox[0], bbox[1]
        return (page, y1, x1)

    return sorted(blocks, key=key)



def json_to_documents(json_path: str) -> List[Document]:
    """
    读取 MinerU JSON，转换为 Document 列表
    :param json_path:
    :return:
    """
    info = parse_report_info(json_path)
    base_meta = {
        "source_file": os.path.basename(json_path),
        "ticker": info.get("ticker", "UNKNOWN"),
        "company": info.get("company", "UNKNOWN"),
        "year": info.get("year", "UNKNOWN"),
        "report_tag": info.get("report_tag", "UNKNOWN"),
        "report_type": info.get("report_type", "UNKNOWN"),
        "source_type": "mineru_json",
    }

    with open(json_path, "r", encoding="utf-8") as f:
        blocks = json.load(f)
    if not isinstance(blocks, list):
        raise RuntimeError(f"JSON 顶层不是 list：{json_path}")

    blocks = sort_blocks(blocks)

    doc_title = title_utils.build_doc_title(blocks)

    docs: List[Document] = []
    heading_stack: List[str] = []  # h2, h3, ...

    text_buf: List[str] = []
    buf_page: Optional[int] = None

    def flush_text() -> None:
        nonlocal text_buf
        content = "\n".join([x for x in text_buf if x.strip()]).strip()
        if content:
            md = dict(base_meta)
            md.update(heading_utils.heading_meta(doc_title, heading_stack))
            if buf_page is not None:
                md["page_idx"] = buf_page
                md["page"] = buf_page + 1
            md["chunk_type"] = "text"
            docs.append(Document(page_content=content, metadata=md))
        text_buf = []

    for b in blocks:
        btype = (b.get("type") or "").lower()

        # 丢弃无用类型
        if btype in ("header", "page_number", "image"):
            continue

        page = b.get("page_idx", 0)

        # 页变更时flush，避免跨页导致 page 不准
        if buf_page is None:
            buf_page = page
        elif page != buf_page:
            flush_text()
            buf_page = page

        # 所有table 作为原子块入库，不做长度切分
        if btype == "table":
            flush_text()

            table_body = (b.get("table_body") or "").strip()
            if not table_body:
                continue

            table_footnote = b.get("table_footnote") or []
            content = table_utils.normalize_table_block(table_body, table_footnote)

            md = dict(base_meta)
            md.update(heading_utils.heading_meta(doc_title, heading_stack))
            md["page_idx"] = page
            md["page"] = page + 1
            md["chunk_type"] = "table"
            md["bbox"] = b.get("bbox")
            md["img_path"] = b.get("img_path")
            docs.append(Document(page_content=content, metadata=md))
            continue

        # text：判断是否是标题行（用编码规则 + text_level）
        if btype == "text":
            txt = (b.get("text") or "").strip()
            if not txt:
                continue

            current_h2 = heading_stack[0] if len(heading_stack) >= 1 else ""

            if (b.get("text_level") or "") == 1 and heading_utils.is_heading_text_line_context(txt, current_h2):
                # 是标题：先 flush，再更新标题栈
                flush_text()

                lvl = heading_utils.infer_heading_level(txt)  # 2~7
                idx = lvl - 2  # lvl=2 -> h2 (index 0)

                while len(heading_stack) > idx:
                    heading_stack.pop()
                heading_stack.append(txt)

                # 标题也放进去
                text_buf.append(txt)
                continue

            # 标题和普通正文都进 buffer
            text_buf.append(txt)

            # 达到阈值就 flush，避免过碎
            if sum(len(x) for x in text_buf) >= TEXT_BUFFER_TARGET:
                flush_text()
            continue

    flush_text()

    # text chunk 再做长度切分；table 不切
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", ";", ".", " ", ""],
    )

    final_docs: List[Document] = []
    for d in docs:
        if d.metadata.get("chunk_type") == "table":
            final_docs.append(d)
        else:
            subs = splitter.split_text(d.page_content)
            for s in subs:
                final_docs.append(Document(page_content=s, metadata=dict(d.metadata)))

    for i, d in enumerate(final_docs):
        d.metadata["chunk_id"] = i

    return final_docs



def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("请先设置 OPENAI_API_KEY")

    json_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/*.json"), recursive=True))
    if not json_files:
        raise RuntimeError(f"目录下没找到 json：{DATA_DIR}")

    all_docs: List[Document] = []
    for p in json_files:
        all_docs.extend(json_to_documents(p))

    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)

    vectorstore = Milvus.from_documents(
        documents=all_docs,
        embedding=embeddings,
        # builtin_function=BM25BuiltInFunction(
        #     analyzer_params={"type":"chinese"}
        # ),  # 让 Milvus 自动建 sparse(BM25)
        #vector_field=["dense", "sparse"],  # dense + sparse 同存
        collection_name=COLLECTION_NAME,
        connection_args={"uri": MILVUS_URI},
        drop_old=DROP_OLD,
    )

    print("===== 插入成功 =====")
    print("json files:", len(json_files))
    print("docs upserted:", len(all_docs))
    print("collection:", COLLECTION_NAME)

    # 样例检查：看看是否有 page、是否有 table
    cnt_table = sum(1 for d in all_docs if d.metadata.get("chunk_type") == "table")
    print("table chunks:", cnt_table)
    for d in all_docs[:3]:
        print("\n--- sample ---")
        print(
            {
                k: d.metadata.get(k)
                for k in ["ticker", "company", "year", "report_tag", "chunk_type", "page", "h1", "h2", "h3", "chunk_id"]
            }
        )
        print(d.page_content[:220])


if __name__ == "__main__":
    main()