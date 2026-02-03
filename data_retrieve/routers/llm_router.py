from typing import List, Optional, TypedDict, Literal, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

load_dotenv("./properties.env")
MODEL = os.getenv("OPENAI_MODEL")
model = ChatOpenAI(model=MODEL)

ReportTag = Literal["n","z","1","2","3","4"]

class RouteFix(TypedDict, total=False):
    needs_fix: bool
    ticker: str
    year: str
    report_tag: ReportTag
    company: str
    reason: str
    confidence: float

ROUTE_CHECK_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是金融财报检索的“查询条件校验器”。你的任务不是回答问题，而是检查并修正检索自动生成的过滤条件。\n"
     "一个完整的expr通常包含 ticker（6位数字股票代码）、year（4位年份）、report_tag（报表类型）。\n"
     "比如：expr = 'ticker == \"688981\" and year == \"2021\" and report_tag == \"n\""
     "强约束：\n"
     "1) 不要凭空编造 ticker/year/report_tag；只能从给定候选里选择，或留空。\n"
     "2) 如果信息不足以确定修正，needs_fix=false，并说明需要用户补什么。\n"
     "3) report_tag 只能是：n(年报), z(半年报), 1/2/3/4(季报)。\n"
     "4) 优先相信 candidates中明确出现的 6 位 ticker 和年份,年报类型。"),
    ("human",
     "原始 query:\n{query}\n\n"
     "规则抽取 route:\n{route}\n\n"
     "当前 expr:\n{expr}\n\n"
     "候选公司及其年份和报告类型:\n{candidates}\n\n"
     "请输出 RouteFix 结构（JSON），如果需要修正就给出 ticker/year/report_tag，并解释 reason。")
])

def gpt_validate_and_fix_route(
    query: str,
    route: Dict[str, Any],
    expr: str,
    candidates: List[Dict[str, Any]],
    llm: ChatOpenAI
) -> Dict[str, Any]:

    structured = llm.with_structured_output(RouteFix)

    msg = ROUTE_CHECK_PROMPT.format_messages(
        query=query,
        route=route,
        expr=expr or "",
        candidates=candidates,
    )
    fix = structured.invoke(msg)
    return fix


