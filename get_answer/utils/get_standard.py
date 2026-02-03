import json
from pathlib import Path


def calculate_retrieval_metrics(jsonl_path: str = "eval/eval_results.jsonl"):
    """计算检索评估指标: Hit@5 Rate 和 MRR"""

    hit5_count = 0
    total_count = 0
    mrr_sum = 0.0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line.strip())
            total_count += 1

            # Hit@5: 前5个结果中是否命中
            if record["judge"]["hit5"]:
                hit5_count += 1

            # MRR: 1 / 第一个命中的排名
            first_hit_rank = record["judge"]["first_hit_rank"]
            if isinstance(first_hit_rank, int):  # 如果有命中
                mrr_sum += 1.0 / first_hit_rank

    # 计算指标
    hit5_rate = hit5_count / total_count if total_count > 0 else 0
    mrr = mrr_sum / total_count if total_count > 0 else 0

    # 输出结果
    print(f"总查询数: {total_count}")
    print(f"Hit@5 命中数: {hit5_count}")
    print(f"\n{'=' * 50}")
    print(f"Hit@5 Rate: {hit5_rate:.2%}")
    print(f"MRR (Mean Reciprocal Rank): {mrr:.4f}")
    print(f"{'=' * 50}")

    return {
        "total": total_count,
        "hit5_count": hit5_count,
        "hit5_rate": hit5_rate,
        "mrr": mrr
    }



# 使用示例
if __name__ == "__main__":
    metrics = calculate_retrieval_metrics()
