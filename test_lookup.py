"""检索效果测试：直接运行，不需要真实 API key

验证 embedding 语义检索能对不同问法命中正确条目，
并打印 top-3 相似度分数，方便调整 agent.py 里的 SIM_THRESHOLD 阈值。
"""
import os
os.environ.setdefault("DEEPSEEK_API_KEY", "sk-test")

import numpy as np
import agent

queries = [
    "2022世界杯冠军是谁",
    "去年世界杯谁夺冠了",       # 换说法，应命中世界杯相关条目
    "梅西拿了几个金球奖",
    "皇马一共拿了几个欧冠",
    "什么是越位",
    "点球怎么判",
    "明天天气怎么样",           # 无关问题，应返回"没找到"
]

print(f"当前检索方式：{'BGE embedding 语义检索' if agent._HAS_EMBEDDING else 'TF-IDF 降级'}\n")

if agent._HAS_EMBEDDING:
    for q in queries:
        q_emb = agent._model.encode([q], normalize_embeddings=True)[0]
        sims = q_emb @ agent._doc_emb.T
        top = np.argsort(sims)[::-1][:3]
        print(f"Q: {q}")
        for i in top:
            print(f"    {float(sims[i]):.3f}  {agent._DOCS[i][:36]}")
        print(f"    -> 命中: {agent.lookup_db(q)[:36]}\n")
else:
    for q in queries:
        print(f"Q: {q} -> {agent.lookup_db(q)[:36]}\n")
