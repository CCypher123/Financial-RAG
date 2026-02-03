import os
import re
import glob
from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_milvus import Milvus
from dotenv import load_dotenv
import pandas as pd
load_dotenv("../properties.env")
MODEL = os.getenv("OPENAI_MODEL")
model = ChatOpenAI(model=MODEL)

# ======================
# 你在这儿改参数即可
# ======================
MD_DIR = r"../data/中国电信601728"  # MinerU 输出 md 的目录
MILVUS_URI = "http://localhost:19530"
COLLECTION_NAME = "financial_reports_md"
DROP_OLD = True

EMBED_MODEL = "text-embedding-3-large"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120


# ---------- 文件名解析（你之前那套格式） ----------
def parse_report_info(file_path: str) -> Dict[str, str]:
    """
    文件名格式：股票编码-公司名-年份-标识(.md)
    例：601728-中国电信-2021-n.md
    """
    base = os.path.splitext(os.path.basename(file_path))[0]
    m = re.match(r"^(?P<ticker>\d{6})[-_](?P<company>.+?)[-_](?P<year>20\d{2})[-_](?P<tag>[nzNZ1234])$", base)
    if not m:
        return {"ticker": "UNKNOWN", "company": "UNKNOWN", "year": "UNKNOWN", "report_tag": "UNKNOWN", "report_type": "UNKNOWN"}

    tag = m.group("tag").lower()
    type_map = {"n": "年报", "z": "半年报", "1": "一季报", "2": "二季报", "3": "三季报", "4": "四季报"}
    return {
        "ticker": m.group("ticker"),
        "company": m.group("company").strip(),
        "year": m.group("year"),
        "report_tag": tag,
        "report_type": type_map.get(tag, "UNKNOWN"),
    }

HTML_TABLE_RE = re.compile(r"(?is)<table\b.*?</table>")

def replace_html_tables_with_md(md: str) -> str:
    def repl(m: re.Match) -> str:
        html = m.group(0)
        try:
            dfs = pd.read_html(html)
            if not dfs:
                return html
            df = dfs[0].fillna("")
            md_table = df.to_markdown(index=False)
            # 两边加空行，避免和前后文字粘连影响渲染/切分
            return "\n\n" + md_table + "\n\n"
        except Exception:
            # 解析失败就原样返回（至少不破坏内容）
            print("Failure!")
            return html

    return HTML_TABLE_RE.sub(repl, md)

# ---------- 表格保护：识别 Markdown 表格块 ----------
TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$")  # | --- | --- |
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")               # | ... |

def split_preserve_tables(text: str) -> List[Tuple[str, str]]:
    """
    把一段文本拆成 [('text', ...), ('table', ...), ...]
    表格块整体返回，不切烂。
    """
    lines = text.splitlines()
    blocks = []
    buf = []
    i = 0

    def flush_text():
        nonlocal buf
        s = "\n".join(buf).strip()
        if s:
            blocks.append(("text", s))
        buf = []

    while i < len(lines):
        line = lines[i]
        if TABLE_SEP_RE.match(line):
            flush_text()
            start = max(i - 1, 0)
            table_lines = []
            if TABLE_ROW_RE.match(lines[start]):
                table_lines.append(lines[start])
            table_lines.append(line)

            j = i + 1
            while j < len(lines) and TABLE_ROW_RE.match(lines[j]):
                table_lines.append(lines[j])
                j += 1

            blocks.append(("table", "\n".join(table_lines).strip()))
            i = j
            continue

        buf.append(line)
        i += 1

    flush_text()
    return blocks


# ---------- 标题层级修复（你已经调通的版本：这里放你当前可用的 normalize_mineru_headers） ----------
HLINE = re.compile(r"^(#{1,6})\s+(.*)$")
YEAR_RE = re.compile(r"\b20\d{2}\b")
REPORT_HINT_RE = re.compile(r"(年度报告|年报|半年度报告|半年报|季度报告|一季报|二季报|三季报|四季报|报告)")

RE_IMPORTANT = re.compile(r"^重要提示\b")
RE_SECTION = re.compile(r"^第[一二三四五六七八九十百千]+节\b")
RE_CHAPTER = re.compile(r"^第[一二三四五六七八九十百千]+[章篇]\b")

RE_CN_DUNHAO = re.compile(r"^[一二三四五六七八九十百千]+、")
RE_CN_PAREN = re.compile(r"^（[一二三四五六七八九十百千]+）")

RE_NUM_DOT = re.compile(r"^\d+\.\s*")
RE_NUM_PAREN = re.compile(r"^（\d+）")

RE_CIRCLED = re.compile(r"^[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]")
RE_NUM_PAREN2 = re.compile(r"^\d+\)\s*")
RE_UPPER = re.compile(r"^(?:[A-Z]\.\s*|（[A-Z]）)")
RE_LOWER = re.compile(r"^(?:[a-z]\.\s*|（[a-z]）)")

def infer_level(title: str) -> int:
    t = title.strip()
    if RE_IMPORTANT.match(t) or RE_SECTION.match(t) or RE_CHAPTER.match(t):
        return 2
    if RE_CN_DUNHAO.match(t):
        return 3
    if RE_CN_PAREN.match(t):
        return 4
    if RE_NUM_DOT.match(t):
        return 5
    if RE_NUM_PAREN.match(t):
        return 6
    if RE_CIRCLED.match(t) or RE_NUM_PAREN2.match(t) or RE_UPPER.match(t) or RE_LOWER.match(t):
        return 7
    return 3

def strip_heading_marks(line: str) -> str:
    m = HLINE.match(line)
    return m.group(2).strip() if m else line.strip()

def looks_like_report_line(s: str) -> bool:
    return bool(YEAR_RE.search(s) or REPORT_HINT_RE.search(s))

def normalize_mineru_headers(md: str) -> str:
    lines = md.splitlines()
    out = []
    seen_doc_title = False
    i = 0

    while i < len(lines):
        ln = lines[i]
        m = HLINE.match(ln)

        if not m:
            out.append(ln)
            i += 1
            continue

        title = m.group(2).strip()

        # 文档主标题：如果不含年份，向下探测 1~2 行拼接“年度报告行”
        if not seen_doc_title:
            if not YEAR_RE.search(title):
                picked = None
                picked_idx = None
                for j in (i + 1, i + 2):
                    if j >= len(lines):
                        continue
                    cand = strip_heading_marks(lines[j])
                    if not cand:
                        continue
                    if looks_like_report_line(cand):
                        picked = cand
                        picked_idx = j
                        break
                if picked:
                    out.append(f"# {title} {picked}".strip())
                    seen_doc_title = True
                    i = picked_idx + 1
                    continue

            out.append(f"# {title}")
            seen_doc_title = True
            i += 1
            continue

        lvl = infer_level(title)      # 2~7
        md_lvl = min(lvl, 6)          # Markdown 最多 6 层
        out.append(f"{'#' * md_lvl} {title}")
        i += 1

    return "\n".join(out)


# ---------- MD -> Documents ----------
def md_to_documents(md_path: str) -> List[Document]:
    with open(md_path, "r", encoding="utf-8") as f:
        md = f.read()

    md = normalize_mineru_headers(md)
    md = replace_html_tables_with_md(md)
    info = parse_report_info(md_path)
    base_meta = {
        "source_file": os.path.basename(md_path),
        "ticker": info["ticker"],
        "company": info["company"],
        "year": info["year"],
        "report_tag": info["report_tag"],
        "report_type": info["report_type"],
        "source_type": "md",
    }

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
            ("####", "h4"),
            ("#####", "h5"),
            ("######", "h6"),
        ]
    )
    header_docs = header_splitter.split_text(md)

    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", ";", ".", " ", ""],
    )

    out_docs: List[Document] = []
    for sec_idx, hd in enumerate(header_docs):
        sec_meta = dict(base_meta)
        sec_meta.update(hd.metadata or {})
        sec_meta["section_idx"] = sec_idx

        blocks = split_preserve_tables(hd.page_content)
        for btype, btext in blocks:
            if btype == "table":
                md2 = dict(sec_meta)
                md2["chunk_type"] = "table"
                out_docs.append(Document(page_content=btext, metadata=md2))
            else:
                # text：再做长度切分
                subs = size_splitter.split_text(btext)
                for s in subs:
                    md2 = dict(sec_meta)
                    md2["chunk_type"] = "text"
                    out_docs.append(Document(page_content=s, metadata=md2))

    # 全局 chunk_id
    for i, d in enumerate(out_docs):
        d.metadata["chunk_id"] = i

    return out_docs


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("请先设置 OPENAI_API_KEY（PyCharm Run Configuration 里也可以设置）")

    md_files = sorted(glob.glob(os.path.join(MD_DIR, "**/*.md"), recursive=True))
    if not md_files:
        raise RuntimeError(f"在目录下没找到 md：{MD_DIR}")

    all_docs: List[Document] = []
    for p in md_files:
        docs = md_to_documents(p)
        all_docs.extend(docs)

    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)

    _ = Milvus.from_documents(
        documents=all_docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection_args={"uri": MILVUS_URI},
        drop_old=DROP_OLD,
    )

    print("===== INGEST MD DONE =====")
    print("md files:", len(md_files))
    print("docs upserted:", len(all_docs))
    print("milvus:", MILVUS_URI, "collection:", COLLECTION_NAME)

    # 打印几条样例
    for d in all_docs[:3]:
        print("\n--- sample ---")
        print({k: d.metadata.get(k) for k in ["ticker", "company", "year", "report_type", "report_tag", "chunk_type", "h1", "h2", "h3", "chunk_id"]})
        print(d.page_content[:220])


if __name__ == "__main__":
    main()