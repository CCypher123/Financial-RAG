import json
from pathlib import Path
from datetime import datetime
from typing import Dict


def save_timing(query: str, timings: Dict[str, float], output_file: str = "eval/eval_time_results.jsonl"):
    """保存查询耗时到 JSONL 文件

    Args:
        query: 查询语句
        timings: 耗时字典，格式如 {"auto_router": 0.73, "first_retrieve": 1.49, ...}
        output_file: 输出文件路径
    """
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "timings": timings
    }

    with open(output_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
