import sys
import locale

# 兼容非 UTF-8 终端：强制 UTF-8，避免中文在 ascii locale 下报编码错误
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
try:
    locale.setlocale(locale.LC_ALL, "en_US.UTF-8")
except locale.Error:
    pass

import json
import os
from datetime import datetime
from typing import TypedDict

import numpy as np
from openai import OpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.errors import GraphRecursionError

from knowledge_base import FOOTBALL_KNOWLEDGE

# 优先用 embedding 模型做语义检索；未安装时回退到 TF-IDF
try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
    _HAS_EMBEDDING = True
except ImportError:
    _HAS_EMBEDDING = False
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

_api_key = os.getenv("DEEPSEEK_API_KEY") or ""
# 清理可能混入的非 ASCII 字符（中文/中文引号/全角字符），避免 header 编码报错
_api_key = "".join(c for c in _api_key if ord(c) < 128).strip()

client = OpenAI(
    api_key=_api_key,
    base_url="https://api.deepseek.com",
)

# ===== 语义检索器（两段式：向量召回 + rerank 精排） =====
# 第一段：BGE embedding 把 query 和知识库都变成向量，粗筛出 top-k 候选
# 第二段：bge-reranker 交叉编码器对 top-k 精排，取最相关的一条
# 后续升级：向量数据库（Chroma）+ 混合检索（BM25 + 向量）
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"   # 召回模型，约 95MB
RERANK_MODEL = "BAAI/bge-reranker-base"      # 精排模型，约 1.1GB
SIM_THRESHOLD = 0.30                          # 向量粗筛阈值：低于它 = 检索失败
RERANK_TOP_K = 5                              # 召回给 reranker 的候选条数

_DOCS = [item["content"] for item in FOOTBALL_KNOWLEDGE]

if _HAS_EMBEDDING:
    _model = SentenceTransformer(EMBEDDING_MODEL)
    _doc_emb = _model.encode(_DOCS, normalize_embeddings=True)  # 启动时向量化一次

    # reranker 模型下载/加载失败时，优雅降级为纯向量检索
    try:
        _reranker = CrossEncoder(RERANK_MODEL)
        _HAS_RERANK = True
    except Exception:
        _reranker = None
        _HAS_RERANK = False

    def lookup_db(query: str) -> str:
        """两段式检索：向量召回 top-k，再 rerank 精排；低于阈值视为查不到"""
        q = _model.encode([query], normalize_embeddings=True)[0]
        sims = q @ _doc_emb.T
        top_idx = np.argsort(sims)[::-1][:RERANK_TOP_K]

        # 粗筛：最高向量分都低于阈值，说明库里没有相关条目
        if sims[top_idx[0]] < SIM_THRESHOLD:
            return "资料库里没找到"

        # 精排：reranker 对 top-k 重排，取最相关的一条
        if _HAS_RERANK:
            pairs = [[query, _DOCS[i]] for i in top_idx]
            scores = _reranker.predict(pairs)
            best = int(top_idx[int(np.argmax(scores))])
        else:
            best = int(top_idx[0])
        return _DOCS[best]
else:
    # 未安装 embedding 库时的降级方案：字符级 TF-IDF
    _vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 2))
    _matrix = _vectorizer.fit_transform(_DOCS)

    def lookup_db(query: str) -> str:
        sims = cosine_similarity(_vectorizer.transform([query]), _matrix)[0]
        best = int(sims.argmax())
        if sims[best] < 0.15:
            return "资料库里没找到"
        return _DOCS[best]

# ===== 联网搜索（DeepSeek Search API）：本地知识库查不到时，联网兜底 =====
def web_search(query: str) -> str:
    """联网搜索足球信息（DeepSeek Search），返回前几条结果的摘要；失败时返回提示"""
    if not _api_key:
        return "未配置 DEEPSEEK_API_KEY，无法联网搜索"
    try:
        import requests
        # 搜索词自动带上"足球"，帮助搜索引擎定位到足球领域（如"罗本"→"罗本 足球"）
        search_query = query
        if "足球" not in query and "football" not in query.lower():
            search_query = f"{query} 足球"
        resp = requests.post(
            "https://api.deepseek.com/v1/tools/search",
            headers={"Authorization": f"Bearer {_api_key}", "Content-Type": "application/json"},
            json={"query": search_query, "count": 3, "need_content": True},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        if not results:
            return "联网搜索没有找到结果"
        parts = []
        for r in results:
            title = r.get("title", "")
            text = r.get("summary") or r.get("content") or r.get("snippet", "")
            parts.append(f"{title}: {text[:600]}")
        return "\n".join(parts)
    except Exception as e:
        return f"联网搜索失败：{e}"

# ===== 球员统计（API-Football）：免费版仅支持 2022-2024 历史赛季 =====
# 说明（踩坑记录，面试可讲）：
#   1. API-Football 免费套餐查不到当前赛季（errors 提示 only 2022~2024）；
#   2. /players 的 search 参数必须搭配 team 或 league 一起用，否则报错；
#   3. search 参数不接受连字符（如 Al-Nassr 要写成 Al Nassr）。
# 因此这里维护「球员 → 所在球队(2024赛季)」映射，走 team 参数查历史赛季数据。
PLAYER_INFO = {
    "梅西": ("Lionel Messi", "Inter Miami", "Messi"),
    "messi": ("Lionel Messi", "Inter Miami", "Messi"),
    "c罗": ("Cristiano Ronaldo", "Al Nassr", "Ronaldo"),
    "c 罗": ("Cristiano Ronaldo", "Al Nassr", "Ronaldo"),
    "cristiano ronaldo": ("Cristiano Ronaldo", "Al Nassr", "Ronaldo"),
    "哈兰德": ("Erling Haaland", "Manchester City", "Haaland"),
    "haaland": ("Erling Haaland", "Manchester City", "Haaland"),
    "姆巴佩": ("Kylian Mbappe", "Paris Saint Germain", "Mbappe"),
    "mbappe": ("Kylian Mbappe", "Paris Saint Germain", "Mbappe"),
    "贝林厄姆": ("Jude Bellingham", "Real Madrid", "Bellingham"),
    "bellingham": ("Jude Bellingham", "Real Madrid", "Bellingham"),
    "凯恩": ("Harry Kane", "Bayern Munich", "Kane"),
    "kane": ("Harry Kane", "Bayern Munich", "Kane"),
    "萨拉赫": ("Mohamed Salah", "Liverpool", "Salah"),
    "salah": ("Mohamed Salah", "Liverpool", "Salah"),
    "维尼修斯": ("Vinicius Junior", "Real Madrid", "Vinicius"),
    "vinicius": ("Vinicius Junior", "Real Madrid", "Vinicius"),
    "莱万": ("Robert Lewandowski", "Barcelona", "Lewandowski"),
    "lewandowski": ("Robert Lewandowski", "Barcelona", "Lewandowski"),
    "本泽马": ("Karim Benzema", "Al-Ittihad", "Benzema"),
    "benzema": ("Karim Benzema", "Al-Ittihad", "Benzema"),
}

SEASON = 2024  # 免费版能查的最新赛季（免费版仅开放 2022~2024）

def player_stats(query: str) -> str:
    """查球员赛季数据（API-Football 免费版，仅 2022-2024 历史赛季，非实时）"""
    api_key = os.getenv("API_FOOTBALL_KEY")
    if not api_key:
        return "未配置 API_FOOTBALL_KEY，无法查询球员数据"
    key = query.strip().lower()
    info = PLAYER_INFO.get(key)
    if not info:
        return f"未收录球员：{query}（当前仅支持梅西、C罗、哈兰德等热门球星）"
    full_name, team_name, search_name = info
    try:
        import requests
        headers = {"x-apisports-key": api_key}
        base = "https://v3.football.api-sports.io"
        # 1. 搜球队拿 team id（连字符替换为空格，API 不接受连字符）
        r1 = requests.get(f"{base}/teams", headers=headers, params={"search": team_name.replace("-", " ")}, timeout=30)
        r1.raise_for_status()
        d1 = r1.json()
        if d1.get("errors") or not d1.get("results"):
            return f"未找到球队：{team_name}"
        team_id = d1["response"][0]["team"]["id"]
        # 2. 用 team id + 姓氏查球员该赛季统计
        r2 = requests.get(f"{base}/players", headers=headers, params={"team": team_id, "season": SEASON, "search": search_name}, timeout=30)
        r2.raise_for_status()
        d2 = r2.json()
        if d2.get("errors"):
            return f"球员数据接口报错：{d2['errors']}"
        if not d2.get("results"):
            return f"{full_name}：{SEASON} 赛季暂无数据"
        p = d2["response"][0]["player"]
        name, age = p.get("name", full_name), p.get("age", "?")
        lines = [f"{name}（{age}岁）{SEASON} 赛季统计（免费数据源仅支持到 2024 赛季，非实时）："]
        for b in d2["response"]:
            for stat in b.get("statistics", []):
                league = stat.get("league", {}).get("name", "?")
                apps = stat.get("games", {}).get("appearences", 0)
                goals = stat.get("goals", {}).get("total", 0)
                assists = stat.get("goals", {}).get("assists", 0)
                lines.append(f"  {league}：出场{apps} 进球{goals} 助攻{assists}")
        return "\n".join(lines)
    except Exception as e:
        return f"球员数据查询失败：{e}"

# ===== Function Calling 的工具清单（给模型看的说明书） =====
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_football",
            "description": "查询本地足球知识库（世界杯/欧冠冠军、金球奖、球员成就、比赛规则等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要查询的数据关键词，如：2022世界杯冠军"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "联网搜索本地知识库没有的足球信息（球员转会、退役、最新赛果、球队数据等）。只有足球相关问题才调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词，如：罗本退役时间"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "player_stats",
            "description": "查询球员的历史赛季数据（进球数、助攻数，来自足球数据 API，仅支持 2022-2024 赛季、非实时）。用户问球员进球/助攻统计时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "球员名字，如：梅西、C罗"},
                },
                "required": ["query"],
            },
        },
    },
]

# ===== 方案A：State 新增 history（多轮记忆） =====
class State(TypedDict):
    question: str
    answer: str
    tool_result: str
    tool_call: dict
    history: list

# 注入当前日期，帮助模型消解"去年/今年/上届"这类相对时间
CURRENT_DATE = datetime.now().strftime("%Y年%m月%d日")

SYSTEM = (
    f"今天是{CURRENT_DATE}。"
    "你是一位足球知识专家，回答足球相关问题。"
    "回答规则："
    "直接回答用户当前这条消息的问题，不要反问，不要以'如果你想了解别的'之类的邀请式结尾；"
    "每一轮都把用户最新消息当作独立问题，不要假设它在延续或回应上一轮话题，历史对话只是背景参考；"
    "明显与足球无关的问题，简短礼貌拒绝即可。"
    "涉及具体事实时，用对应工具查询，不要凭记忆编造："
    "A. 冠军归属、比赛规则、球员成就 → 查本地知识库（lookup_football）；"
    "B. 球员的进球数、助攻等数据 → 查球员数据（player_stats，注意仅历史赛季、非实时）；"
    "C. 转会、退役、最新赛果等 → 联网搜索（web_search）。"
    "查询时把相对时间（如'上届'）换算成具体年份；注意 2026 年美加墨世界杯已于 2026 年举行。"
    "严格基于工具查询结果回答；工具查不到就说不确定，绝不编造数字。"
)

# ===== agent 节点：思考——直接答，还是发起工具调用 =====
def agent_node(state: State) -> dict:
    messages = [{"role": "system", "content": SYSTEM}] + state["history"]
    content = state["question"]
    if state["tool_result"]:                     # 工具刚返回结果 → 观察后再生成
        content += f"\n\n[工具查询结果] {state['tool_result']}"
    messages.append({"role": "user", "content": content})

    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        tools=TOOLS,                             # 方案B：把工具清单交给模型
    )
    msg = resp.choices[0].message

    if msg.tool_calls:                           # 模型返回的是"调用指令"
        call = msg.tool_calls[0]
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        # 兼容模型偶尔不按 schema 用别的参数名（如 player/metric）
        query = args.get("query") or args.get("player") or state["question"]
        return {"tool_call": {"name": call.function.name, "query": query}}
    return {"answer": msg.content, "tool_call": {}}   # 模型直接给出最终回答

# ===== 工具执行：统一入口，供 tool 节点和流式接口复用 =====
def _execute_tool(name: str, query: str) -> str:
    if name == "web_search":
        return web_search(query)
    if name == "player_stats":
        return player_stats(query)
    # 默认走本地知识库；查不到就联网兜底，不依赖模型二次决策
    result = lookup_db(query)
    if result == "资料库里没找到":
        return web_search(query)
    return result


# ===== tool 节点：执行——真正干活的是代码 =====
def tool_node(state: State) -> dict:
    name = state["tool_call"].get("name", "")
    query = state["tool_call"].get("query", "")
    result = _execute_tool(name, query)
    return {"tool_result": f"查到的资料：{result}", "tool_call": {}}

# ===== 条件边：函数管判断，图管跳转 =====
def route(state: State) -> str:
    if state["answer"]:
        return "finish"
    if state["tool_call"]:
        return "call_tool"
    return "finish"

def build_app():
    graph = StateGraph(State)
    graph.add_node("agent", agent_node)
    graph.add_node("tool", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"call_tool": "tool", "finish": END})
    graph.add_edge("tool", "agent")              # 真循环：查完资料回来继续思考
    return graph.compile()

app = build_app()


# ===== 流式对话：完整工具循环 + 最终流式生成（与命令行 /chat 完全一致） =====
def stream_chat(question: str, history: list):
    """执行工具循环（非流式决策），最后一跳流式生成答案。

    这样流式接口与命令行走相同的工具选择逻辑，避免"两次调用"的脆弱设计
    导致模型把工具调用以文本输出（<tool_call>...）或复读输入。
    """
    messages = [{"role": "system", "content": SYSTEM}] + list(history)
    pending = question

    for _ in range(3):  # 最多 3 轮工具调用，防死循环
        msgs = list(messages)
        if pending:
            msgs.append({"role": "user", "content": pending})
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=msgs,
            tools=TOOLS,
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            # 模型决定直接回答 → 流式生成最终答案
            stream = client.chat.completions.create(
                model="deepseek-chat", messages=msgs, stream=True,
            )
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
            return
        call = msg.tool_calls[0]
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        query = args.get("query") or args.get("player") or question
        result = _execute_tool(call.function.name, query)
        # 回填工具调用与结果，供下一轮模型观察
        messages.append({"role": "assistant", "content": None, "tool_calls": [call.model_dump()]})
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        pending = ""

    # 兜底：工具循环耗尽仍无答案时，直接流式回答
    stream = client.chat.completions.create(
        model="deepseek-chat", messages=messages, stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


if __name__ == "__main__":
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("错误：请先设置环境变量 DEEPSEEK_API_KEY")
        raise SystemExit(1)
    print("足球知识专家启动（多轮记忆 + Function Calling），输入 exit 退出。")
    history = []                                 # 方案A：跨轮次的历史
    while True:
        q = input("你: ")
        if q.strip().lower() in ("exit", "quit", "退出"):
            break
        try:
            result = app.invoke(
                {"question": q, "answer": "", "tool_result": "", "tool_call": {}, "history": history},
                config={"recursion_limit": 10},  # 防死循环：最多转 10 步
            )
            print(f"助手: {result['answer']}\n")
            history.append({"role": "user", "content": q})
            history.append({"role": "assistant", "content": result["answer"]})
            if len(history) > 20:                # 记忆裁剪：只留最近 10 轮，控制 token 开销
                history = history[-20:]
        except GraphRecursionError:
            print("助手: 循环步数超限，已强制终止本轮。\n")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"本轮出错，已跳过：{e}\n")
