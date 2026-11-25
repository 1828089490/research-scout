"""每一轮开始时，拼出放在当前问题前面的上下文。

A 区指令和 B 区工具由 agent.py 通过 instructions、tools 参数传入；这里拼的是：
C 论文库目录 → D2 最近几轮的原文 → 最近一轮回答引用的原文。
D1 摘要（第 4 步）和 G 区任务状态（第 5 步）以后加在这里。
"""

import os
import sys
from uuid import UUID

import psycopg
from dotenv import load_dotenv

from conversations import ENCODING, Turn, load_answers, load_window_turns
from display import display_mapping, to_internal

CATALOG_MAX_TOKENS = 1000
# D2 只算问题和回答的词元；最近一轮附带的引用原文另算
WINDOW_MAX_TOKENS = 3000


def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


def build_catalog(conn: psycopg.Connection) -> str:
    # C 区：论文库里有哪些论文。模型据此知道能填哪些 arxiv_ids、库里没有的论文要去别处找
    rows = conn.execute(
        "SELECT arxiv_id, title FROM papers WHERE ingest_status = 'ready' ORDER BY added_at DESC"
    ).fetchall()
    if not rows:
        return "论文库目前是空的。"
    header = f"论文库目录（共 {len(rows)} 篇）。用户提到其中的论文时，用这里的编号填 arxiv_ids："
    lines = [header]
    used = count_tokens(header)
    for i, (arxiv_id, title) in enumerate(rows):
        line = f"- {arxiv_id}  {title}"
        if used + count_tokens(line) > CATALOG_MAX_TOKENS:
            # 论文多了放不下：只列最近加入的，其余的提示用检索
            lines.append(f"- ……还有 {len(rows) - i} 篇没有列出，可以用 search_library 检索")
            break
        lines.append(line)
        used += count_tokens(line)
    return "\n".join(lines)


def select_window(turns: list[Turn]) -> list[Turn]:
    # turns 从新到旧排列。从最近一轮往前取，累计超过上限就停；最近一轮无论多长都保留。
    # 返回时改成从旧到新，方便按顺序放进上下文
    window = []
    used = 0
    for turn in turns:
        if window and used + turn.tokens > WINDOW_MAX_TOKENS:
            break
        window.append(turn)
        used += turn.tokens
    return list(reversed(window))


def format_cited(turn: Turn) -> str:
    # 最近一轮回答引用的原文：用户追问"【5】说的是什么"时，模型不用重新检索
    parts = [f"第 {turn.turn_index} 轮回答引用的原文（编号沿用，可以继续引用）："]
    for number, source in sorted(turn.citations.items(), key=lambda item: int(item[0])):
        parts.append(f"【{number}】{source['title']} ({source['arxiv_id']}) · {source['section']}\n{source['content']}")
    return "\n\n".join(parts)


def build_history(
    conn: psycopg.Connection, conversation_id: UUID | None, mapping: dict[int, int]
) -> tuple[list[dict], int]:
    """返回（放在当前问题前面的消息列表，当前是第几轮）。mapping 是到上一轮为止的显示编号。"""
    messages = [{"role": "developer", "content": build_catalog(conn)}]
    turns = load_window_turns(conn, conversation_id) if conversation_id else []
    if not turns:
        return messages, 1

    window = select_window(turns)
    first = window[0].turn_index
    if first > 1:
        # 让模型知道前面还有内容，只是没放进来（第 4 步以后由摘要补上）
        messages.append({"role": "developer", "content": f"第 1–{first - 1} 轮的内容没有放进上下文。"})
    for turn in window:
        # 数据库里存的是用户的原始输入，其中的【k】是显示编号，换回内部编号
        question = to_internal(turn.question, mapping)
        # 只给用户消息标轮次：给助手消息也标的话，模型容易模仿，在自己的回答开头也写上"[第 n 轮]"
        messages.append({"role": "user", "content": f"[第 {turn.turn_index} 轮] {question}"})
        messages.append({"role": "assistant", "content": turn.answer})
    if window[-1].citations:
        messages.append({"role": "developer", "content": format_cited(window[-1])})
    return messages, turns[0].turn_index + 1


if __name__ == "__main__":
    # 打印某个对话下一轮会拼出的上下文，看看模型实际看到了什么
    # 用法：uv run python context.py [对话 id]，不给 id 表示新对话
    load_dotenv()
    conversation_id = UUID(sys.argv[1]) if len(sys.argv) > 1 else None
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        mapping = display_mapping(load_answers(conn, conversation_id)) if conversation_id else {}
        messages, turn_index = build_history(conn, conversation_id, mapping)
    print(f"下一轮是第 {turn_index} 轮，当前问题前面有 {len(messages)} 条消息")
    for message in messages:
        print(f"\n--- {message['role']}  {count_tokens(message['content'])} 词元")
        print(message["content"][:300])
