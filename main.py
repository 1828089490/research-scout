import os
import secrets
from uuid import UUID

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from openai import OpenAI
from pydantic import BaseModel

from agent import run_turn
from context import build_history
from conversations import conversation_exists, load_answers, load_citations, save_turn
from display import display_mapping, to_display, to_internal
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
            citations, answers = Citations(), []
        elif conversation_exists(conn, req.conversation_id):
            citations, answers = load_citations(conn, req.conversation_id), load_answers(conn, req.conversation_id)
        else:
            raise HTTPException(status_code=404, detail="对话不存在")
        mapping = display_mapping(answers)  # 到上一轮为止：内部编号 -> 显示编号
        history, turn_index = build_history(conn, req.conversation_id, mapping)
        # 发给模型的问题：用户写的【k】换回内部编号，再带上轮次标记；存进数据库的是用户的原始输入
        question = to_internal(req.question, mapping)
        result = run_turn(conn, client, f"[第 {turn_index} 轮] {question}", citations=citations, history=history)
        # 回答生成之后才写库：中途出错时不会留下一个只有问题、没有回答的对话
        conversation_id, turn_index = save_turn(conn, req.conversation_id, req.question, result.answer, result.cited)
    # 给用户看的回答和引用列表：换成显示编号（加上这一轮新引用的来源），引用列表按显示编号排列
    mapping = display_mapping(answers + [result.answer])
    answer = to_display(result.answer, mapping)
    return {
        "conversation_id": conversation_id,
        "turn_index": turn_index,
        "question": req.question,
        "answer": answer,
        # 回答里用到的编号及来源，前端用 link 跳到 arXiv 原文的对应位置
        "citations": [
            {"number": mapping[n], "arxiv_id": s.arxiv_id, "title": s.title, "section": s.section, "link": s.link}
            for n, s in sorted(result.cited.items(), key=lambda item: mapping[item[0]])
        ],
        "steps": len(result.steps),
        # 每一步调用了哪些工具：方便排查，以后前端也可以显示"正在检索……"
        "tool_calls": [call for step in result.steps for call in step.tool_calls],
        "seconds": round(result.seconds, 1),
    }
