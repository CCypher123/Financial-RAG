"""
Heading 识别相关函数
提取文档中的标题层级结构
"""
import re
from typing import Dict, List, Optional


# Heading 识别的正则规则（财报内部的常用层级）
RE_IMPORTANT = re.compile(r"^重要提示")
RE_SECTION = re.compile(r"^第[一二三四五六七八九十百千]+节")
RE_CHAPTER = re.compile(r"^第[一二三四五六七八九十百千]+[章篇]")

RE_CN_DUNHAO = re.compile(r"^[一二三四五六七八九十百千]+、")
RE_CN_PAREN = re.compile(r"^（[一二三四五六七八九十百千]+）")

RE_NUM_DOT = re.compile(r"^\d+\.\s*")
RE_NUM_PAREN = re.compile(r"^（\d+）")

RE_CIRCLED = re.compile(r"^[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]")
RE_NUM_PAREN2 = re.compile(r"^\d+\)\s*")  # 1）2）
RE_UPPER = re.compile(r"^(?:[A-Z]\.\s*|（[A-Z]）)")
RE_LOWER = re.compile(r"^(?:[a-z]\.\s*|（[a-z]）)")


def infer_heading_level(title: str) -> int:
    """
    返回真实层级：2~7（1 留给 doc_title）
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
    return 0  # 0 表示非标题



def heading_meta(doc_title: Optional[str], stack_h2_to_hn: List[str]) -> Dict[str, str]:
    """
    生成heading相关的metadata
    """
    md: Dict[str, str] = {}
    md["h1"] = (doc_title or "").strip()

    # 先全量补齐，以固定schema
    for i in range(2, 7):  # h2~h6
        md[f"h{i}"] = ""

    # 再填充值，最多填到 h6
    for i, t in enumerate(stack_h2_to_hn[:5]):
        md[f"h{i + 2}"] = (t or "").strip()

    return md


def is_heading_text_line_context(txt: str, current_h2: str) -> bool:
    """
    判断文本是否是标题
    :param txt:
    :param current_h2: h2的标题内容
    :return:
    """
    lvl = infer_heading_level(txt)
    if lvl == 0:
        return False

    # 在“重要提示”下面，不把“一、二、三、...”当标题
    # 只允许 h2 级别的结构性标题（重要提示 / 第X节 / 第X章）
    if current_h2 == "重要提示" and lvl >= 3:
        return False
    return True