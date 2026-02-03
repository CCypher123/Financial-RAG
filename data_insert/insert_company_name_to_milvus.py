import os
import re
import json
from typing import Dict, List, Set

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_milvus import Milvus, BM25BuiltInFunction

# ========= 配置 =========
load_dotenv("./properties.env")

MILVUS_URI = os.getenv("MILVUS_URI")
DATA_DIR = os.getenv("COMPANY_DATA_DIR")
COLLECTION_NAME = os.getenv("COMPANY_COLLECTION_NAME")
DROP_OLD = os.getenv("COMPANY_DROP_OLD")
EMBED_MODEL = os.getenv("EMBED_MODEL")

FOLDER_RE = re.compile(r"^(?P<company>.+?)(?P<ticker>\d{6})$")
# FILE_RE = re.compile(
#     r"^(?P<ticker>\d{6})[-_](?P<company>.+?)[-_](?P<year>20\d{2})[-_](?P<tag>[nzNZ1234])\.(?:pdf|json|md)$"
# )
FILE_RE = re.compile(
    r"^(?P<ticker>\d{6})[-_](?P<company>.+?)[-_](?P<year>20\d{2})[-_](?P<tag>[nzNZ1234])\.(?:pdf)$"
)


def scan_company_catalog(data_root: str) -> List[Document]:
    """
    每个公司生成一条 Document。
    metadata 里用 JSON 字符串保存 年份-报告类型 arrays
    """
    rows: Dict[str, Dict] = {}

    for folder in os.listdir(data_root):
        folder_path = os.path.join(data_root, folder)
        if not os.path.isdir(folder_path):
            continue

        m = FOLDER_RE.match(folder)
        if not m:
            continue

        company = m.group("company")
        ticker = m.group("ticker")

        report_keys: Set[str] = set()
        for fn in os.listdir(folder_path):
            fm = FILE_RE.match(fn)
            if not fm:
                continue
            year = fm.group("year")
            tag = fm.group("tag").lower()
            report_keys.add(f"{year}-{tag}")


        # 合并同 ticker（防御性）
        if ticker not in rows:
            rows[ticker] = {
                "ticker": ticker,
                "company": company,
                "report_keys": set(report_keys),
            }
        else:
            rows[ticker]["report_keys"] |= set(report_keys)
            if len(company) > len(rows[ticker]["company"]):
                rows[ticker]["company"] = company

    docs: List[Document] = []
    for ticker, r in rows.items():
        report_keys = sorted(list(r["report_keys"]))

        text = r["company"]
        text += f" | {ticker}"

        md = {
            "ticker": ticker,
            "company": r["company"],
            # 不用 ARRAY 类型，先存 JSON 字符串（可能会稳定些？）
            "report_keys_json": json.dumps(report_keys, ensure_ascii=False),
        }
        docs.append(Document(page_content=text, metadata=md))

    if not docs:
        raise RuntimeError(f"data_root={data_root} 没扫到公司目录，请检查目录名是否形如 中国电信601728")

    return docs




def main()-> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("请先设置 OPENAI_API_KEY")

    catalog_docs = scan_company_catalog(DATA_DIR)
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)

    vs = Milvus.from_documents(
        documents=catalog_docs,
        embedding=embeddings,
        builtin_function=BM25BuiltInFunction(
            analyzer_params={"type": "chinese"}
        ),
        vector_field=["dense", "sparse"],
        connection_args={"uri": MILVUS_URI},
        collection_name=COLLECTION_NAME,
        drop_old=DROP_OLD,
    )


if __name__ == "__main__":
    main()