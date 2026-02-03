import os
import re
import glob
from typing import Dict, List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_milvus import Milvus

from dotenv import load_dotenv
load_dotenv("../properties.env")
MODEL = os.getenv("OPENAI_MODEL")
model = ChatOpenAI(model=MODEL)


# ======================
# 你在这儿改参数即可
# ======================
PDF_DIR = r"../data/中国电信601728"  # 改成你的目录（建议用绝对路径）
MILVUS_URI = "http://localhost:19530"
COLLECTION_NAME = "financial_reports"
DROP_OLD = True  # 第一次建议 True，后续增量入库用 False

EMBED_MODEL = "text-embedding-3-large"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120


import os
import re
from typing import Dict

def parse_report_info(file_path: str) -> Dict[str, str]:
    """
    文件名格式：
      股票编码-公司名-年份-标识.pdf
    例：601728-中国电信-2021-n.pdf
    标识：
      n = 年报
      z = 半年报
      1/2/3/4 = 一/二/三/四季报
    """
    base = os.path.splitext(os.path.basename(file_path))[0]

    # 支持 '-' 或 '_' 作为分隔（有的人会混用）
    m = re.match(r"^(?P<ticker>\d{6})[-_](?P<company>.+?)[-_](?P<year>20\d{2})[-_](?P<tag>[nzNZ1234])$", base)
    if not m:
        return {
            "ticker": "UNKNOWN",
            "company": "UNKNOWN",
            "year": "UNKNOWN",
            "report_type": "UNKNOWN",
            "report_tag": "UNKNOWN",
        }

    ticker = m.group("ticker")
    company = m.group("company").strip()
    year = m.group("year")
    tag = m.group("tag").lower()

    type_map = {
        "n": "年报",
        "z": "半年报",
        "1": "一季报",
        "2": "二季报",
        "3": "三季报",
        "4": "四季报",
    }

    report_type = type_map.get(tag, "UNKNOWN")

    return {
        "ticker": ticker,
        "company": company,
        "year": year,
        "report_type": report_type,  # 人类可读
        "report_tag": tag,           # 原始标识，方便精确过滤
    }


def clean_text(s: str) -> str:
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def load_pdf_pages(pdf_path: str) -> List[Document]:
    """按页读取 PDF，并补齐 metadata（公司、年份、报告类型、页码等）"""
    loader = PyPDFLoader(pdf_path)
    page_docs = loader.load()  # one Document per page

    info = parse_report_info(pdf_path)

    out: List[Document] = []
    for d in page_docs:
        text = clean_text(d.page_content)
        if not text:
            continue

        md = dict(d.metadata or {})
        page0 = md.get("page", 0)
        page1 = int(page0) + 1 if isinstance(page0, int) else page0

        md.update({
            "ticker": info["ticker"],
            "company": info["company"],
            "year": info["year"],
            "report_type": info["report_type"],
            "report_tag": info["report_tag"],
            "source_file": os.path.basename(pdf_path),
            "page": page1,
            "chunk_type": "text",
        })
        out.append(Document(page_content=text, metadata=md))
    return out


def split_into_chunks(pages: List[Document]) -> List[Document]:
    """第一版：递归切分（先不做“标题优先切分”，后面我们再升级）"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", ";", ".", " ", ""],
    )
    chunks = splitter.split_documents(pages)

    # 加个 chunk_id，便于调试
    out = []
    for i, c in enumerate(chunks):
        md = dict(c.metadata or {})
        md["chunk_id"] = i
        out.append(Document(page_content=c.page_content, metadata=md))
    return out


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("请先在环境变量里设置 OPENAI_API_KEY（PyCharm Run Configuration 也可以设置）")

    pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "**/*.pdf"), recursive=True))
    if not pdf_files:
        raise RuntimeError(f"在目录下没找到 PDF：{PDF_DIR}")

    # 1) load pages
    all_pages: List[Document] = []
    for p in pdf_files:
        all_pages.extend(load_pdf_pages(p))

    # 2) split
    chunks = split_into_chunks(all_pages)

    # 3) build embeddings
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)

    # 4) upsert to milvus
    _ = Milvus.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection_args={"uri": MILVUS_URI},
        drop_old=DROP_OLD,
    )

    # 5) quick sanity print
    print("===== INGEST DONE =====")
    print(f"PDF files: {len(pdf_files)}")
    print(f"Pages loaded: {len(all_pages)}")
    print(f"Chunks upserted: {len(chunks)}")
    print(f"Milvus: {MILVUS_URI}  Collection: {COLLECTION_NAME}")

    # 打印几条看看 metadata 是否正确
    for d in chunks[:3]:
        print("\n--- sample chunk ---")
        print({k: d.metadata.get(k) for k in ["company", "year", "report_type", "source_file", "page", "chunk_id"]})
        print(d.page_content[:200])


if __name__ == "__main__":
    main()