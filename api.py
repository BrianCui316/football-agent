"""FastAPI 服务：把足球 Agent 包装成 REST API

启动：
    uvicorn api:app --reload

测试：
    curl -X POST http://127.0.0.1:8000/chat \
         -H "Content-Type: application/json" \
         -d '{"question":"上届世界杯冠军是谁"}'
"""
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
