import os
import secrets
from uuid import UUID

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from openai import OpenAI
from pydantic import BaseModel

from agent import run_turn
from conversations import conversation_exists, load_citations, save_turn
from tools import Citations

load_dotenv()
DATABASE_URL = os.environ["DATABASE_URL"]
ACCESS_CODE = os.environ["ACCESS_CODE"]

client = OpenAI()
app = FastAPI()


class AskRequest(BaseModel):
    question: str
    conversation_id: UUID | None = None  # 不填表示开始一个新对话


@app.get("/")
def hello():
    return {"message": "你好"}


@app.post("/ask")
def ask(req: AskRequest, x_access_code: str | None = Header(default=None)):
    if x_access_code is None or not secrets.compare_digest(x_access_code, ACCESS_CODE):
        raise HTTPException(status_code=401, detail="访问口令错误")

    # 每个请求单独打开一个数据库连接，用完关闭；以后请求多了再换成连接池
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        if req.conversation_id is None:
            citations = Citations()
        elif conversation_exists(conn, req.conversation_id):
            citations = load_citations(conn, req.conversation_id)
        else:
            raise HTTPException(status_code=404, detail="对话不存在")
        result = run_turn(conn, client, req.question, citations=citations)
        # 回答生成之后才写库：中途出错时不会留下一个只有问题、没有回答的对话
        conversation_id, turn_index = save_turn(conn, req.conversation_id, req.question, result.answer, result.cited)
    return {
        "conversation_id": conversation_id,
        "turn_index": turn_index,
        "question": req.question,
        "answer": result.answer,
        # 回答里用到的编号及来源，前端用 link 跳到 arXiv 原文的对应位置
        "citations": [
            {"number": n, "arxiv_id": s.arxiv_id, "title": s.title, "section": s.section, "link": s.link}
            for n, s in result.cited.items()
        ],
        "steps": len(result.steps),
        "seconds": round(result.seconds, 1),
    }
