import os
import re
import json
import glob

DATA_DIR = "data"
OUT_PATH = "eval/queries.jsonl"

FILENAME_RE = re.compile(
    r"^(?P<ticker>\d{6})[-_](?P<company>.+?)[-_](?P<year>20\d{2})[-_](?P<tag>[nzNZ1234])$"
)

def iter_reports(data_dir: str):
    # 递归找 pdf（你也可以改成 json）
    pdfs = glob.glob(os.path.join(data_dir, "**/*.pdf"), recursive=True)
    for p in sorted(pdfs):
        base = os.path.splitext(os.path.basename(p))[0]
        m = FILENAME_RE.match(base)
        if not m:
            continue
        tag = m.group("tag").lower()
        if tag != "n":  # 这里只做年报
            continue
        yield {
            "path": p.replace("\\", "/"),
            "ticker": m.group("ticker"),
            "company": m.group("company").strip(),
            "year": m.group("year"),
            "report_tag": tag,
        }

def make_two_questions(r):
    company = r["company"]
    year = r["year"]
    ticker = r["ticker"]
    tag = r["report_tag"]

    q1 = f"请总结{year}年{company}的主营业务构成与经营亮点（驱动因素/重要变化）。"
    q2 = f"请给出{year}年{company}的营业收入、净利润、经营活动现金流净额（如披露）及其变动特点。"
    q3 = f"请给出{year}年{company}分业务（或分产品/分地区）收入结构、占比及同比变化（如披露）。"

    # 评估时直接用 expr 限定在单篇报告范围（公平！）
    filt = {"ticker": ticker, "year": year, "report_tag": tag}

    items = [
        {
            "id": f"{ticker}_{year}_{tag}_text",
            "query": q1,
            "filter": filt,
            "question_type": "text",
            "expected_evidence": "text",
            "source_file": os.path.basename(r["path"]),
        },
        {
            "id": f"{ticker}_{year}_{tag}_table",
            "query": q2,
            "filter": filt,
            "question_type": "table",
            "expected_evidence": "table",
            "source_file": os.path.basename(r["path"]),
        },
        {
            "id": f"{ticker}_{year}_{tag}_struct_table",
            "query": q3,
            "filter": filt,
            "question_type": "table_struct",
            "expected_evidence": "table",
            "source_file": os.path.basename(r["path"]),
        },
    ]
    return items

def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    rows = []
    for r in iter_reports(DATA_DIR):
        rows.extend(make_two_questions(r))

    # 写 jsonl
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    print("reports:", len(rows) // 2)
    print("questions:", len(rows))
    print("saved:", OUT_PATH)
    print("sample:", rows[0])

if __name__ == "__main__":
    main()