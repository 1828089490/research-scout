"""对话记录的读写：对话表（一个对话一行）和轮次表（一轮一行）。"""

from dataclasses import asdict, dataclass
from uuid import UUID

import psycopg
import tiktoken
from psycopg.types.json import Jsonb

from tools import Citations, Source

# 和 chunker.py 一样用 cl100k_base 数词元。gpt-5-mini 实际的分词方式不同，
# 但滑动窗口只需要近似值；而且 cl100k_base 已经预下载进 Docker 镜像，运行时不用联网
ENCODING = tiktoken.get_encoding("cl100k_base")
TITLE_MAX_CHARS = 50


@dataclass
class Turn:
    turn_index: int
    question: str
    answer: str
    citations: dict  # 编号（字符串）-> 来源快照
    tokens: int


def conversation_exists(conn: psycopg.Connection, conversation_id: UUID) -> bool:
    row = conn.execute("SELECT 1 FROM conversations WHERE id = %s", (conversation_id,)).fetchone()
    return row is not None


def load_citations(conn: psycopg.Connection, conversation_id: UUID) -> Citations:
    # 把这个对话以前各轮引用过的块装进编号表：
    # 同一个块再出现时沿用原编号，新的块从已有的最大编号 + 1 开始
    citations = Citations()
    rows = conn.execute(
        "SELECT citations FROM turns WHERE conversation_id = %s ORDER BY turn_index",
        (conversation_id,),
    ).fetchall()
    for (turn_citations,) in rows:
        for number, source in turn_citations.items():
            citations.add_known(int(number), Source(**source))
    return citations


def load_answers(conn: psycopg.Connection, conversation_id: UUID) -> list[str]:
    # 这个对话各轮的原始回答，从早到晚；用来算显示编号
    rows = conn.execute(
        "SELECT answer FROM turns WHERE conversation_id = %s ORDER BY turn_index", (conversation_id,)
    ).fetchall()
    return [row[0] for row in rows]


def load_summary(conn: psycopg.Connection, conversation_id: UUID) -> tuple[dict | None, int]:
    # 返回（摘要，摘要覆盖到第几轮）；还没有摘要时是 (None, 0)
    row = conn.execute(
        "SELECT summary, summary_through_turn FROM conversations WHERE id = %s", (conversation_id,)
    ).fetchone()
    return row[0], row[1]


def save_summary(conn: psycopg.Connection, conversation_id: UUID, summary: dict, through_turn: int) -> None:
    # 只允许往前推：同一个对话同时来了两个请求、都做了压缩时，较旧的那份不会覆盖较新的
    conn.execute(
        """
        UPDATE conversations SET summary = %s, summary_through_turn = %s
        WHERE id = %s AND summary_through_turn < %s
        """,
        (Jsonb(summary), through_turn, conversation_id, through_turn),
    )


def load_window_turns(conn: psycopg.Connection, conversation_id: UUID, limit: int = 50) -> list[Turn]:
    # 摘要还没有覆盖到的轮次，从新到旧排列；滑动窗口从这里面挑
    rows = conn.execute(
        """
        SELECT turns.turn_index, turns.question, turns.answer, turns.citations, turns.tokens
        FROM turns
        JOIN conversations ON conversations.id = turns.conversation_id
        WHERE turns.conversation_id = %s AND turns.turn_index > conversations.summary_through_turn
        ORDER BY turns.turn_index DESC
        LIMIT %s
        """,
        (conversation_id, limit),
    ).fetchall()
    return [Turn(*row) for row in rows]


def save_turn(
    conn: psycopg.Connection,
    conversation_id: UUID | None,
    question: str,
    answer: str,
    cited: dict[int, Source],
    search_results: list[dict] | None = None,
) -> tuple[UUID, int]:
    """把一轮问答写进数据库；conversation_id 为 None 时先新建对话。返回（对话 id，第几轮）。

    search_results 是这一轮 search_arxiv 搜到的论文（前端的卡片），只给前端重新打开对话时显示，
    从来不读回上下文、也不交给摘要：工具结果只活一轮，以后还要用的只有被引用来源的快照。
    """
    tokens = len(ENCODING.encode(question)) + len(ENCODING.encode(answer))
    # 存的是来源的完整快照（含原文），而不只是 chunk_id：
    # 论文有新版本时 ingest.py 会删掉旧块重新切，旧的 chunk_id 就不存在了，历史引用不能跟着失效
    citations = Jsonb({str(number): asdict(source) for number, source in cited.items()})

    # 新建对话、写入这一轮、更新对话时间，三件事要么全部生效，要么全部不生效
    with conn.transaction():
        if conversation_id is None:
            title = " ".join(question.split())[:TITLE_MAX_CHARS]
            conversation_id = conn.execute(
                "INSERT INTO conversations (title) VALUES (%s) RETURNING id", (title,)
            ).fetchone()[0]
        # FOR UPDATE 锁住这个对话：同一个对话同时来两个请求时，后一个要等前一个写完，
        # 否则两个请求会算出同一个轮次编号
        conn.execute("SELECT 1 FROM conversations WHERE id = %s FOR UPDATE", (conversation_id,))
        turn_index = conn.execute(
            "SELECT COALESCE(MAX(turn_index), 0) + 1 FROM turns WHERE conversation_id = %s",
            (conversation_id,),
        ).fetchone()[0]
        conn.execute(
            """
            INSERT INTO turns (conversation_id, turn_index, question, answer, citations, tokens, search_results)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (conversation_id, turn_index, question, answer, citations, tokens, Jsonb(search_results) if search_results else None),
        )
        conn.execute("UPDATE conversations SET updated_at = now() WHERE id = %s", (conversation_id,))
    return conversation_id, turn_index
