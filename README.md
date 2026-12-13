# Football Agent — 足球知识问答 Agent

一个基于 **LangGraph + DeepSeek** 的 RAG 系统，实现「语义检索 → 重排精排 → 生成」的完整链路，支持时间消歧、防幻觉、流式输出，并配有完整的评测体系。

## 核心特性

- **语义检索**：BGE embedding 向量召回，理解语义而非字面匹配（"去年世界杯" ≈ "2022 世界杯"）
- **重排精排**：bge-reranker 交叉编码器精排，检索准确率从 **76.2% 提升到 100%**
- **时间消歧**：注入当前日期 + 相对时间改写，正确回答"上届/去年"类问题
- **防幻觉**：严格基于检索结果回答，RAGAS 忠实度（faithfulness）0.748
- **流式输出**：SSE 协议逐 token 返回，前端逐字渲染
- **联网搜索**：DeepSeek Search API，本地知识库查不到就联网兜底
- **球员实时数据**：API-Football，结构化查询球员进球、助攻
- **完整评测**：检索层评测（`eval.py`）+ 端到端评测（`ragas_eval.py`）

## 架构

```mermaid
flowchart LR
    A[浏览器 HTML 前端] -->|POST /chat/stream| B[FastAPI api.py]
    B --> C[Agent 工具选择]
    C --> D[本地知识库<br/>BGE + rerank]
    C --> E[联网搜索<br/>DeepSeek Search]
    C --> F[球员数据<br/>API-Football]
    D --> G[DeepSeek 生成]
    E --> G
    F --> G
    G -->|SSE 逐 token| A
```

三层数据源各司其职：**本地知识库**提供精选稳定知识，**联网搜索**兜底静态事实（历史、规则），**球员数据 API**提供实时结构化数据（进球、助攻）。

## 评测结果

**检索层评测**（21 条评测集，含换说法、昵称、无关问题负例）：

| 策略 | 准确率 |
|---|---|
| 纯向量 top-1 | 76.2% |
| 向量 + rerank | **100%** |

**端到端评测**（RAGAS，18 条正例）：

| 指标 | 分数 |
|---|---|
| context_recall（召回率） | 1.000 |
| answer_relevancy（相关性） | 0.804 |
| faithfulness（忠实度） | 0.748 |

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 设置环境变量
export DEEPSEEK_API_KEY="你的key"      # https://platform.deepseek.com 申请
export API_FOOTBALL_KEY="你的key"      # 可选：球员实时数据（dashboard.api-football.com）
export HF_HUB_OFFLINE=1                 # 模型已缓存时，离线加载更快

# 3. 启动服务
uvicorn api:app

# 4. 浏览器访问 http://127.0.0.1:8000 开始对话
```

也可以直接在终端跑命令行版本：

```bash
python agent.py
```

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 聊天前端页面 |
| GET | `/health` | 健康检查 |
| POST | `/chat` | 单轮问答（非流式） |
| POST | `/chat/stream` | 流式问答（SSE） |

请求体：

```json
{ "question": "上届世界杯冠军是谁", "history": [] }
```

## 项目结构

```
football-agent/
├── agent.py            # Agent 核心：LangGraph 状态图 + 两段式检索
├── knowledge_base.py   # 足球知识库（16 条结构化知识）
├── api.py              # FastAPI 服务（REST + SSE 流式）
├── static/index.html   # Web 聊天前端
├── eval.py             # 检索层评测（纯向量 vs rerank）
├── eval_dataset.json   # 评测集（21 条）
├── ragas_eval.py       # RAGAS 端到端评测
├── test_lookup.py      # 检索效果调试脚本
└── requirements.txt    # 依赖清单
```

## 技术栈

Python / LangGraph / DeepSeek API / BGE embedding / bge-reranker / FastAPI / SSE / RAGAS / API-Football
