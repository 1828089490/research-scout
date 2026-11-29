import os
import secrets
from pathlib import Path
from uuid import UUID

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from openai import OpenAI
from pydantic import BaseModel

from chat import ConversationNotFound, ask

load_dotenv()
DATABASE_URL = os.environ["DATABASE_URL"]
ACCESS_CODE = os.environ["ACCESS_CODE"]

client = OpenAI()
# 关掉自动生成的接口文档（/docs、/redoc、/openapi.json）：服务对公网开放后，不把接口清单公开出去
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


class AskRequest(BaseModel):
    question: str
    conversation_id: UUID | None = None  # 不填表示开始一个新对话
    web_search: bool = False  # 前端的“联网搜索”开关，打开时 Agent 才能去 arXiv 搜


# 前端只有一个页面，和接口放在同一个服务里：浏览器从同一个地址拿页面、调接口，不用处理跨域
STATIC_DIR = Path(__file__).parent / "static"


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


# 给人和监控程序确认“服务活着”用：/ 改成返回页面后，原来的检查接口挪到这里
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
# 函数名不能叫 ask，否则会遮住上面从 chat 导入的 ask
def ask_endpoint(req: AskRequest, x_access_code: str | None = Header(default=None)):
    if x_access_code is None or not secrets.compare_digest(x_access_code, ACCESS_CODE):
        raise HTTPException(status_code=401, detail="访问口令错误")

    # 每个请求单独打开一个数据库连接，用完关闭；以后请求多了再换成连接池
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        try:
            return ask(conn, client, req.conversation_id, req.question, web_search=req.web_search)
        except ConversationNotFound:
            raise HTTPException(status_code=404, detail="对话不存在")
