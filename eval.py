"""检索评测：对比「纯向量 top-1」vs「向量 + rerank」的命中准确率

运行：python eval.py（不需要真实 API key，只测检索层）
输出两种策略在评测集上的准确率，用数据量化 rerank 的价值。
"""
import json
import os
os.environ.setdefault("DEEPSEEK_API_KEY", "sk-test")

import numpy as np
import agent
from knowledge_base import FOOTBALL_KNOWLEDGE

# title -> content 映射，用于把 expected 的 title 转成 content 比对
TITLE2CONTENT = {item["title"]: item["content"] for item in FOOTBALL_KNOWLEDGE}


def load_dataset(path="eval_dataset.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def search_pure_vector(question: str):
    """纯向量：BGE 召回取 top-1，不经过 rerank"""
    q = agent._model.encode([question], normalize_embeddings=True)[0]
    sims = q @ agent._doc_emb.T
    best = int(sims.argmax())
    if sims[best] < agent.SIM_THRESHOLD:
        return None
    return agent._DOCS[best]


def search_full(question: str):
    """完整两段式：向量召回 + rerank 精排（当前 lookup_db）"""
    result = agent.lookup_db(question)
    return None if result == "资料库里没找到" else result


def check(expected_title, result_content):
    if expected_title is None:
        return result_content is None
    return result_content == TITLE2CONTENT.get(expected_title)


def main():
    dataset = load_dataset()
    strategies = [
        ("纯向量 top-1", search_pure_vector),
        ("向量 + rerank", search_full),
    ]

    print(f"评测集共 {len(dataset)} 条\n")
    for name, func in strategies:
        correct = 0
        print(f"========== {name} ==========")
        for item in dataset:
            q = item["question"]
            expected = item.get("expected")
            try:
                result = func(q)
                ok = check(expected, result)
            except Exception as e:
                result = f"ERROR: {e}"
                ok = False
            if ok:
                correct += 1
                print(f"  ✅ {q}")
            else:
                exp = expected or "（没找到）"
                got = (result[:24] + "...") if result else "（没找到）"
                print(f"  ❌ {q}\n      期望: {exp} | 实际: {got}")
        print(f"  >>> 准确率: {correct}/{len(dataset)} = {correct/len(dataset):.1%}\n")


if __name__ == "__main__":
    main()
