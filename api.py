"""FastAPI 服务：把足球 Agent 包装成 REST API

启动：
    uvicorn api:app --reload

测试：
    curl -X POST http://127.0.0.1:8000/chat \
         -H "Content-Type: application/json" \
         -d '{"question":"上届世界杯冠军是谁"}'
"""
import json
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

import agent

app = FastAPI(
    title="Football Agent API",
    description="足球知识问答 Agent 的 REST API（LangGraph + BGE 检索 + rerank 精排）",
)

# 允许跨域，方便前端（同源或直接打开 HTML）调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str
    history: list = []


class ChatResponse(BaseModel):
    answer: str


@app.get("/", response_class=HTMLResponse)
def index():
    """返回聊天前端页面"""
    with open(os.path.join(os.path.dirname(__file__), "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """单轮问答：输入问题，返回 Agent 的回答"""
    result = agent.app.invoke(
        {
            "question": req.question,
            "answer": "",
            "tool_result": "",
            "tool_call": {},
            "history": req.history,
        },
        config={"recursion_limit": 10},
    )
    return ChatResponse(answer=result["answer"])


def _extract_player_name(question: str) -> str:
    """用 LLM 判断问题是否在问球员数据，是则提取球员名"""
    try:
        r = agent.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "判断用户问题是否在询问某个足球球员的数据（进球数、助攻、出场次数等）。"
                        "如果是，只输出该球员的名字（如：梅西、C罗）；如果不是，只输出「无」。"
                    ),
                },
                {"role": "user", "content": question},
            ],
        )
        name = (r.choices[0].message.content or "").strip()
        if name and name != "无":
            return name
    except Exception:
        pass
    return ""


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """流式问答：先改写相对时间 + 检索，再流式生成"""
    # 1. 时间消歧：用 LLM 把"上届/去年"等相对时间改写成具体年份
    rewritten = req.question
    try:
        r = agent.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"今天是{agent.CURRENT_DATE}。"
                        "注意：2026 年美加墨世界杯已于 2026 年举行，是最近一届世界杯。"
                        "把用户问题中的相对时间（如'上届''去年''最近'）改写成具体年份。"
                        "只输出改写后的问题，不要任何解释；没有相对时间就原样输出。"
                    ),
                },
                {"role": "user", "content": req.question},
            ],
        )
        if r.choices and r.choices[0].message.content:
            rewritten = r.choices[0].message.content.strip()
    except Exception:
        pass

    # 2. 检索：本地知识库 → 球员数据 → 联网搜索，三层依次兜底
    ctx = agent.lookup_db(rewritten)
    if ctx == "资料库里没找到":
        player_name = _extract_player_name(req.question)
        if player_name:
            ctx = agent.player_stats(player_name)
        if ctx == "资料库里没找到" or ctx.startswith("未配置") or ctx.startswith("未找到球员") or ctx.startswith("球员数据查询失败"):
            ctx = agent.web_search(rewritten)
            if ctx.startswith("未配置") or ctx.startswith("联网搜索失败"):
                ctx = "资料库里没找到"
    contexts = [] if ctx == "资料库里没找到" else [ctx]

    async def generate():
        messages = [{"role": "system", "content": agent.SYSTEM}] + req.history
        content = req.question
        if contexts:
            content += f"\n\n[工具查询结果] {contexts[0]}"
        messages.append({"role": "user", "content": content})

        try:
            stream = agent.client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                stream=True,
            )
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
