"""评测库：从主库复制一份冻结的底库；每条用例开始前，从底库重建评测库。

用法（项目根目录）：
  python evals/eval_db.py make-base   第一次，或论文库变了以后：主库 -> 底库，并清空底库里的对话和记忆
  python evals/eval_db.py reset       手动从底库重建评测库（运行器每条用例都会自动做）
  python evals/eval_db.py info        看主库、底库、评测库各有多少论文、块、对话、记忆

主库只当复制的来源，评测从不往里写。复制用 CREATE DATABASE ... TEMPLATE：文件级复制，比导出再导入快得多，
但它要求来源库此刻没有别的连接。所以 make-base 之前要先停掉 app 容器、关掉连着主库的 psql。
"""

import os
import sys
from urllib.parse import urlsplit, urlunsplit

import psycopg
from dotenv import load_dotenv
from psycopg import sql

BASE_DB = "research_scout_eval_base"
EVAL_DB = "research_scout_eval"

load_dotenv()
# 在导入时就记下主库地址：运行器之后会把环境变量 DATABASE_URL 换成评测库
MAIN_URL = os.environ["DATABASE_URL"]


def url_for(dbname: str) -> str:
    # 同一个 PostgreSQL 服务里的另一个库：只换地址里的库名，用户名、密码、主机、端口不变
    return urlunsplit(urlsplit(MAIN_URL)._replace(path="/" + dbname))


def main_db_name() -> str:
    return urlsplit(MAIN_URL).path.lstrip("/")


def copy_db(source: str, target: str) -> None:
    if target == main_db_name():
        raise RuntimeError("目标是主库，拒绝覆盖")
    # 连到维护库 postgres 上执行：不能删除或复制自己正连着的库
    with psycopg.connect(url_for("postgres"), autocommit=True) as conn:
        # WITH (FORCE)：上次评测中途退出、留下了连接时，也能删掉
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(target)))
        conn.execute(sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(sql.Identifier(target), sql.Identifier(source)))


def make_base() -> None:
    main = main_db_name()
    if main in (BASE_DB, EVAL_DB):
        sys.exit(f"DATABASE_URL 指向的是 {main}，应该指向主库")
    try:
        copy_db(main, BASE_DB)
    except psycopg.errors.ObjectInUse:
        sys.exit(
            f"主库 {main} 还有别的连接，没法复制。先停掉 app 容器（docker compose stop app），"
            "关掉连着主库的 psql，再运行一次；建完再 docker compose start app"
        )
    with psycopg.connect(url_for(BASE_DB), autocommit=True) as conn:
        # 开发时留下的对话和记忆不能带进评测：每条用例的起始状态只由用例自己决定
        conn.execute("TRUNCATE conversations, memories RESTART IDENTITY CASCADE")
    print(f"已从 {main} 复制出底库 {BASE_DB}，并清空了对话和记忆")
    info()


def reset() -> str:
    copy_db(BASE_DB, EVAL_DB)
    return url_for(EVAL_DB)


def counts(dbname: str) -> str:
    try:
        with psycopg.connect(url_for(dbname)) as conn:
            row = conn.execute(
                """
                SELECT (SELECT count(*) FROM papers WHERE ingest_status = 'ready'),
                       (SELECT count(*) FROM chunks),
                       (SELECT count(*) FROM conversations),
                       (SELECT count(*) FROM memories)
                """
            ).fetchone()
    except psycopg.OperationalError:
        return "不存在"
    return f"论文 {row[0]} 篇（ready），块 {row[1]}，对话 {row[2]}，记忆 {row[3]}"


def info() -> None:
    for label, name in (("主库", main_db_name()), ("底库", BASE_DB), ("评测库", EVAL_DB)):
        print(f"{label} {name}：{counts(name)}")


if __name__ == "__main__":
    commands = {"make-base": make_base, "reset": lambda: print("已重建评测库：", EVAL_DB), "info": info}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    if sys.argv[1] == "reset":
        reset()
    commands[sys.argv[1]]()
