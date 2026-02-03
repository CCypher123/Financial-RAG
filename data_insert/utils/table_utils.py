"""
表格相关函数
HTML 表格转 TSV
"""
import re
import pandas as pd
from typing import List, Any, Optional
from io import StringIO


# HTML 表格的正则
HTML_TABLE_RE = re.compile(r"(?is)<table\b.*?</table>")


def html_table_to_tsv(html: str) -> str:
    """
    把 HTML 表格转成 TSV 格式文本
    :param html:
    :return:
    """
    dfs = pd.read_html(StringIO(html))
    if not dfs:
        return html

    df = dfs[0].fillna("")

    def clean(x: Any) -> str:
        s = "" if x is None else str(x)
        s = s.replace("\n", " ").replace("\r", " ")
        s = re.sub(r"\s+", " ", s).strip()
        return s

    cols = list(df.columns)
    auto_cols = all(isinstance(c, (int, float)) for c in cols)  # 0/1/2 这种

    lines = []
    # pandas 读出来的表格，有时会没有列名（全是数字索引）,会引入不必要的噪声
    # 只有当列名不是 0/1/2 才输出表头
    if not auto_cols:
        lines.append("\t".join(clean(c) for c in cols))

    for _, row in df.iterrows():
        lines.append("\t".join(clean(v) for v in row.tolist()))

    return "\n".join(lines)


def normalize_table_block(table_body: str, footnotes: Optional[List[str]] = None) -> str:
    """
    提取表格部分，转为tsv后把脚注拼上（脚注可能很重要，有时含单位/口径说明）
    """
    body = table_body.strip()

    # 抠出 <table> ... </table> 再转
    m = HTML_TABLE_RE.search(body)
    table_html = m.group(0) if m else body

    md_table = html_table_to_tsv(table_html)

    if footnotes:
        fn = "\n".join([f"- {x.strip()}" for x in footnotes if isinstance(x, str) and x.strip()])
        if fn:
            md_table = md_table.strip() + "\n\n表注/脚注：\n" + fn

    return md_table.strip()