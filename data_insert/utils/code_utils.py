import os
import re
import json

DIR_RE = re.compile(r"^(?P<company>.+?)(?P<ticker>\d{6})$")

def build_company_map_from_dirs(root_dir: str) -> dict:
    mp = {}
    for name in os.listdir(root_dir):
        p = os.path.join(root_dir, name)
        if not os.path.isdir(p):
            continue
        m = DIR_RE.match(name)
        if not m:
            continue
        company = m.group("company").strip()
        ticker = m.group("ticker")
        mp[company] = ticker
    return mp

# 启动时生成并保存
root = "./data"
company_map = build_company_map_from_dirs(root)
with open("company_map.json", "w", encoding="utf-8") as f:
    json.dump(company_map, f, ensure_ascii=False, indent=2)