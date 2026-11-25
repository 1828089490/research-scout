import os
import secrets

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from openai import OpenAI
from pydantic import BaseModel

from agent import run_turn

load_dotenv()
DATABASE_URL = os.environ["DATABASE_URL"]
ACCESS_CODE = os.environ["ACCESS_CODE"]

client = OpenAI()
app = FastAPI()


class AskRequest(BaseModel):
    question: str


@app.get("/")
def hello():
    return {"message": "你好"}


@app.post("/ask")
def ask(req: AskRequest, x_access_code: str | None = Header(default=None)):
    if x_access_code is None or not secrets.compare_digest(x_access_code, ACCESS_CODE):
        raise HTTPException(status_code=401, detail="访问口令错误")

    # 每个请求单独打开一个数据库连接，用完关闭；以后请求多了再换成连接池
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        result = run_turn(conn, client, req.question)
    return {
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
