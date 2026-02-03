import json
from pathlib import Path
from collections import defaultdict


def analyze_timing_results(jsonl_path: str = "eval/eval_time_results.jsonl"):
    """读取 JSONL 并计算各阶段平均耗时"""

    # 收集所有耗时数据
    all_timings = defaultdict(list)
    total_queries = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line.strip())
            total_queries += 1

            # 收集每个阶段的耗时
            for stage, time_cost in record["timings"].items():
                all_timings[stage].append(time_cost)

    # 计算平均值
    print(f"总查询数: {total_queries}\n")
    print("=" * 50)
    print(f"{'阶段':<20} {'平均耗时(秒)':<15} {'样本数':<10}")
    print("=" * 50)

    averages = {}
    for stage, times in all_timings.items():
        avg = sum(times) / len(times)
        averages[stage] = avg
        print(f"{stage:<20} {avg:<15.4f} {len(times):<10}")

    print("=" * 50)

    return averages


# 使用示例
if __name__ == "__main__":
    avg_results = analyze_timing_results()
