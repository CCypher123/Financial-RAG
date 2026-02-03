import re
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

MD_PATH = r"../data/中国电信601728/601728-中国电信-2021-n.md"

import re

# ===== 编码模式 =====
RE_IMPORTANT = re.compile(r"^重要提示\b")
RE_SECTION = re.compile(r"^第[一二三四五六七八九十百千]+节\b")
RE_CHAPTER = re.compile(r"^第[一二三四五六七八九十百千]+[章篇]\b")  # 可选：第一章/第一篇

RE_CN_DUNHAO = re.compile(r"^[一二三四五六七八九十百千]+、")
RE_CN_PAREN = re.compile(r"^（[一二三四五六七八九十百千]+）")

RE_NUM_DOT = re.compile(r"^\d+\.\s*")
RE_NUM_PAREN = re.compile(r"^（\d+）")

RE_CIRCLED = re.compile(r"^[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]")
RE_NUM_PAREN2 = re.compile(r"^\d+\)\s*")  # 1）2）
RE_UPPER = re.compile(r"^(?:[A-Z]\.\s*|（[A-Z]）)")
RE_LOWER = re.compile(r"^(?:[a-z]\.\s*|（[a-z]）)")

HLINE = re.compile(r"^(#{1,6})\s+(.*)$")  # Markdown 标题行
H1_RE = re.compile(r"^(#)\s+(.*)$")
TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$")
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")

YEAR_RE = re.compile(r"\b20\d{2}\b")
REPORT_HINT_RE = re.compile(r"(年度报告|年报|半年度报告|半年报|季度报告|一季报|二季报|三季报|四季报|报告)")

def infer_level(title: str) -> int:
    """
    返回“真实层级”（2~7）。1 留给文档主标题。
    """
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

    # 兜底：像标题但无法识别编码时，默认给 3（相当于“一、”那层）
    return 3

def strip_heading_marks(line: str) -> str:
    m = HLINE.match(line)
    return m.group(2).strip() if m else line.strip()
def looks_like_report_line(s: str) -> bool:
    s = s.strip()
    return bool(YEAR_RE.search(s) or REPORT_HINT_RE.search(s))

def normalize_mineru_headers(md: str) -> str:
    """
    MinerU 把标题都变成 # 的情况下：
    - 第一条标题保留为 #（文档主标题）
    - 后续根据编码恢复为 ##~######（>6 的压到 ######）
    """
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

        # ===== 文档主标题处理（第一条标题）=====
        if not seen_doc_title:
            if not YEAR_RE.search(title):
                picked = None
                picked_idx = None

                # 向下最多看两行：i+1, i+2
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
                    merged = f"{title} {picked}".strip()
                    out.append(f"# {merged}")
                    seen_doc_title = True
                    i = picked_idx + 1  # 跳过被拼接的那一行
                    continue

            out.append(f"# {title}")
            seen_doc_title = True
            i += 1
            continue

        # ===== 其他标题：按你之前的 infer_level 推断层级 =====
        lvl = infer_level(title)   # 你之前写的 2~7
        md_lvl = min(lvl, 6)
        out.append(f"{'#' * md_lvl} {title}")
        i += 1

    return "\n".join(out)

def split_preserve_tables(text: str):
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
            start = max(i-1, 0)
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

def main():
    with open(MD_PATH, "r", encoding="utf-8") as f:
        md = f.read()

    # 关键：把 MinerU 全是 # 的标题恢复为 ##~######（按财报编码）
    md = normalize_mineru_headers(md)

    # 关键：把 headers_to_split_on 扩到 6 级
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
    print("header docs:", len(header_docs))

    size_splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)

    total_chunks = 0
    for di, d in enumerate(header_docs[:5]):  # 先看前 5 段
        content = d.page_content
        blocks = split_preserve_tables(content)

        for btype, btext in blocks:
            if btype == "table":
                total_chunks += 1
            else:
                # 非表格才做长度切分
                sub = size_splitter.split_text(btext)
                total_chunks += len(sub)

        print(f"\n--- section {di+1} meta={d.metadata} ---")
        print(content[:400])

    print("\nestimated chunks (first 5 sections only):", total_chunks)

if __name__ == "__main__":
    main()