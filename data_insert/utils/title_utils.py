"""
识别文档第一页，即本身的标题。
"""
import re
from typing import Dict, List, Any, Optional

# 标题的正则表达式，如：
# 中芯国际集成电路制造有限公司2021年年度报告
COMPANY_RE = re.compile(r".+?有限公司")
YEAR_RE = re.compile(r"\b20\d{2}\b")
REPORT_HINT_RE = re.compile(r"(年度报告|年报|半年度报告|半年报|季度报告|一季报|二季报|三季报|四季报|报告)")


def build_doc_title(blocks: List[Dict[str, Any]], max_scan_blocks: int = 10) -> Optional[str]:
    """
    在前 max_scan_blocks 个 block 里找一个像“公司名 + 年度报告”的标题。
    优先使用 text 里的长标题行；找不到就返回 None。
    """
    title = ""
    for b in blocks[:max_scan_blocks]:
        if b.get("type") != "text" or b.get("page_idx") != 0 or b.get("text_level") is None:
            continue
        txt = (b.get("text") or "").strip()


        if COMPANY_RE.search(txt) or YEAR_RE.search(txt) or REPORT_HINT_RE.search(txt):
            title += txt

    return title
