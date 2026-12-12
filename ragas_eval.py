"""RAGAS 端到端评测：评「生成答案」的质量（不只测检索）

指标：
- faithfulness（忠实度）：答案是否忠于检索到的上下文，有没有编造（防幻觉）
- answer_relevancy（答案相关性）：答案是否切题
- context_recall（上下文召回）：参考答案的信息是否被检索到

运行：python ragas_eval.py
需要真实 DEEPSEEK_API_KEY（生成答案 + 判官评分都要调 LLM）
"""
import os
import json

import agent
from knowledge_base import FOOTBALL_KNOWLEDGE

TITLE2CONTENT = {item["title"]: item["content"] for item in FOOTBALL_KNOWLEDGE}


def collect_samples():
    """对评测集里的每个正例，跑完整流程，收集 question/answer/contexts/ground_truth"""
    with open("eval_dataset.json", encoding="utf-8") as f:
        raw = json.load(f)
    positives = [x for x in raw if x.get("expected") is not None]

    samples = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for item in positives:
        q = item["question"]
        # 生成答案（完整 agent 流程：检索 + LLM 生成）
        result = agent.app.invoke(
            {"question": q, "answer": "", "tool_result": "", "tool_call": {}, "history": []},
            config={"recursion_limit": 10},
        )
        answer = result["answer"]
        # 检索到的上下文
        ctx = agent.lookup_db(q)
        contexts = [] if ctx == "资料库里没找到" else [ctx]
        # 参考答案（知识库里的标准内容）
        gt = TITLE2CONTENT.get(item["expected"], "")

        samples["question"].append(q)
        samples["answer"].append(answer)
        samples["contexts"].append(contexts)
        samples["ground_truth"].append(gt)
        print(f"  已收集: {q}")
    return samples


def main():
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_recall
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_openai import ChatOpenAI
    from langchain_huggingface import HuggingFaceEmbeddings

    samples = collect_samples()
    print(f"\n共收集 {len(samples['question'])} 条样本，开始 RAGAS 评分...\n")

    # 判官 LLM（DeepSeek，OpenAI 兼容接口）
    judge = LangchainLLMWrapper(ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0,
    ))
    # embeddings 复用本地 BGE（和项目一致）
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    )

    dataset = Dataset.from_dict(samples)
    metrics = [faithfulness, answer_relevancy, context_recall]
    result = evaluate(dataset, metrics=metrics, llm=judge, embeddings=embeddings)

    df = result.to_pandas()
    print("========== 逐条分数 ==========")
    for i, row in df.iterrows():
        print(f"Q{i + 1}: {samples['question'][i]}")
        print(f"   faithfulness={row['faithfulness']:.2f}  "
              f"answer_relevancy={row['answer_relevancy']:.2f}  "
              f"context_recall={row['context_recall']:.2f}")

    print("\n========== 均值 ==========")
    print(f"faithfulness（忠实度）:     {df['faithfulness'].mean():.3f}")
    print(f"answer_relevancy（相关性）: {df['answer_relevancy'].mean():.3f}")
    print(f"context_recall（召回率）:   {df['context_recall'].mean():.3f}")


if __name__ == "__main__":
    main()
