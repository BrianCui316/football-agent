"""检索效果测试：直接运行，不需要真实 API key

对比展示两段式检索的效果：
1. 向量召回阶段：BGE embedding 的 top-k 相似度排序
2. 精排阶段：reranker 重排后最终命中的条目
"""
import os
os.environ.setdefault("DEEPSEEK_API_KEY", "sk-test")

import numpy as np
import agent

queries = [
    "2022世界杯冠军是谁",
    "去年世界杯谁夺冠了",       # 关键测试：向量会误命中"世界杯历史"，rerank 应修正
    "梅西拿了几个金球奖",
    "皇马一共拿了几个欧冠",
    "什么是越位",
    "点球怎么判",
    "明天天气怎么样",           # 无关问题，应返回"没找到"
]

if agent._HAS_EMBEDDING:
    print(f"召回模型：{agent.EMBEDDING_MODEL}")
    if agent._HAS_RERANK:
        print(f"精排模型：{agent.RERANK_MODEL}（已加载）\n")
    else:
        print("精排模型：未加载，退回纯向量检索\n")

    for q in queries:
        q_emb = agent._model.encode([q], normalize_embeddings=True)[0]
        sims = q_emb @ agent._doc_emb.T
        top = np.argsort(sims)[::-1][:agent.RERANK_TOP_K]
        print(f"Q: {q}")
        print(f"   [向量召回 top-{agent.RERANK_TOP_K}]")
        for i in top:
            print(f"     {float(sims[i]):.3f}  {agent._DOCS[i][:28]}")
        print(f"   -> 最终命中: {agent.lookup_db(q)[:40]}\n")
else:
    print("TF-IDF 降级模式\n")
    for q in queries:
        print(f"Q: {q} -> {agent.lookup_db(q)[:40]}\n")
