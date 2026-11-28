"""每一轮开始时，拼出放在当前问题前面的上下文。

A 区指令和 B 区工具由 agent.py 通过 instructions、tools 参数传入；这里拼的是：
C 用户档案（长期记忆）和论文库目录 → D1 摘要 → D2 最近几轮的原文 → 最近一轮回答引用的原文。
D2 超过高水位时，先把最早的几轮压进摘要（懒压缩：用到时才做）。
用户在对话里提出的要求没有单独的区域：还在窗口里时模型读原文，滑出窗口后由摘要的 requirements 保留。
"""

import os
import sys
import time
from dataclasses import dataclass, field
from uuid import UUID

import psycopg
from dotenv import load_dotenv
from openai import OpenAI

from conversations import ENCODING, Turn, load_answers, load_citations, load_summary, load_window_turns, save_summary
from display import display_mapping, to_internal
from memory import load_memories, render_profile
from summarizer import SummaryError, render_summary, summarize
from tools import Citations, ready_papers

CATALOG_MAX_TOKENS = 1000
# D2 的高低水位，只算问题和回答的词元：超过高水位时，把最早的几轮压进摘要，直到降到低水位。
# 这样不用每轮都写摘要（Onyx 是用到 85% 时触发，压完只留约 20%）
WINDOW_HIGH_TOKENS = 3000
WINDOW_LOW_TOKENS = 1500
# 最近一轮附带的引用原文单独算，有自己的上限
CITED_MAX_TOKENS = 2000


@dataclass
class History:
    messages: list[dict]  # 放在当前问题前面的消息
    turn_index: int  # 当前是第几轮
    compressed: list[int] = field(default_factory=list)  # 这一轮开始时新压进摘要的轮次
    summary_seconds: float = 0.0
    summary_error: str | None = None  # 摘要失败、走了退路时的原因
    window_turns: list[int] = field(default_factory=list)  # 原文放进了 D2 的轮次；read_turns 不再重复返回
    recent_questions: list[str] = field(default_factory=list)  # 窗口里各轮用户的原话，update_memory 判断时要看
    # 回答检查要用：上下文里给了原文的编号（最近一轮引用的块）；用户的要求（长期记忆在前、摘要里的要求在后，后面的为准）
    cited_numbers: set[int] = field(default_factory=set)
    requirement_texts: list[str] = field(default_factory=list)


def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


def build_catalog(conn: psycopg.Connection) -> str:
    # C 区：论文库里有哪些论文。模型据此知道能填哪些 arxiv_ids、库里没有的论文要去别处找
    # 带上第一版的发表年份：用户限定了时间范围时，模型据此知道哪些论文在范围内
    rows = conn.execute(
        "SELECT arxiv_id, title, extract(year FROM published_at)::int FROM papers"
        " WHERE ingest_status = 'ready' ORDER BY added_at DESC"
    ).fetchall()
    if not rows:
        return "论文库目前是空的。"
    header = f"论文库目录（共 {len(rows)} 篇）。用户提到其中的论文时，用这里的编号填 arxiv_ids："
    lines = [header]
    used = count_tokens(header)
    for i, (arxiv_id, title, year) in enumerate(rows):
        line = f"- {arxiv_id} ({year})  {title}"
        if used + count_tokens(line) > CATALOG_MAX_TOKENS:
            # 论文多了放不下：只列最近加入的，其余的提示用检索
            lines.append(f"- ……还有 {len(rows) - i} 篇没有列出，可以用 search_library 检索")
            break
        lines.append(line)
        used += count_tokens(line)
    return "\n".join(lines)


def split_window(turns: list[Turn]) -> tuple[list[Turn], list[Turn]]:
    """turns 是摘要之后的全部轮次，从新到旧。返回（留在窗口里的，要压进摘要的），都按从旧到新排列。"""
    if sum(t.tokens for t in turns) <= WINDOW_HIGH_TOKENS:
        return list(reversed(turns)), []
    # 超过高水位：从最近一轮往前留，留到低水位为止；最近一轮无论多长都留
    keep = []
    used = 0
    for turn in turns:
        if keep and used + turn.tokens > WINDOW_LOW_TOKENS:
            break
        keep.append(turn)
        used += turn.tokens
    return list(reversed(keep)), list(reversed(turns[len(keep):]))


def format_cited(turn: Turn) -> tuple[str, set[int]]:
    """最近一轮回答引用的原文：用户追问"【5】说的是什么"时，模型不用重新检索。

    返回（文字，原文真正放进来的编号）。超出上限没放进来的编号不算：回答检查不把它们当成"看得到原文"，
    read_turns 也照样会返回它们的原文。
    """
    parts = [f"第 {turn.turn_index} 轮回答引用的原文（编号沿用，可以继续引用）："]
    used = count_tokens(parts[0])
    omitted, shown = [], set()
    for number, source in sorted(turn.citations.items(), key=lambda item: int(item[0])):
        part = f"【{number}】{source['title']} ({source['arxiv_id']}) · {source['section']}\n{source['content']}"
        if len(parts) > 1 and used + count_tokens(part) > CITED_MAX_TOKENS:
            omitted.append(number)
            continue
        parts.append(part)
        shown.add(int(number))
        used += count_tokens(part)
    if omitted:
        parts.append(f"（编号 {'、'.join(omitted)} 的原文超出了长度上限，没有放进来，需要时可以用 read_turns 读）")
    return "\n\n".join(parts), shown


def summary_marks(conn: psycopg.Connection, summary: dict, citations: Citations) -> tuple[set[int], dict[str, bool]]:
    """摘要渲染时要加的两种标记，由程序查事实得出（见 summarizer.render_summary）：
    来源是 arXiv 摘要的编号；不在论文库里的论文 -> 是否只看过摘要（这个对话里没引用过它正文的块）。
    论文在不在库每轮现查：用 add_paper 加进来以后，标记就自动消失。
    """
    abstract_numbers = {n for n, s in citations.sources.items() if s.kind == "abstract"}
    paper_ids = [p["arxiv_id"] for p in summary["papers"]]
    ready = ready_papers(conn, paper_ids) if paper_ids else {}
    chunk_papers = {s.arxiv_id for s in citations.sources.values() if s.kind == "chunk"}
    missing = {a: a not in chunk_papers for a in paper_ids if a not in ready}
    return abstract_numbers, missing


def build_history(
    conn: psycopg.Connection,
    client: OpenAI | None,
    conversation_id: UUID | None,
    mapping: dict[int, int],
    citations: Citations,
    compress: bool = True,
) -> History:
    """mapping 是到上一轮为止的显示编号；citations 是这个对话的编号表。compress=False 只预览、不调用模型。"""
    messages = []
    # C 区：用户档案在前，论文库目录在后。两者都很少变，放在前面能命中 prompt caching；
    # 每轮都从表里读最新的，不冻结快照：新写入的记忆下一轮就生效
    memories = load_memories(conn)
    profile = render_profile(memories)
    if profile:
        messages.append({"role": "developer", "content": profile})
    messages.append({"role": "developer", "content": build_catalog(conn)})
    memory_texts = [m.content for m in memories]
    if conversation_id is None:
        return History(messages, 1, requirement_texts=memory_texts)

    summary, through = load_summary(conn, conversation_id)
    turns = load_window_turns(conn, conversation_id)
    history = History(messages, (turns[0].turn_index if turns else through) + 1)

    keep, older = split_window(turns)
    if older and compress:
        start = time.perf_counter()
        try:
            summary = summarize(client, summary, older, mapping, set(citations.sources))
            through = older[-1].turn_index
            save_summary(conn, conversation_id, summary, through)
            history.compressed = [t.turn_index for t in older]
        except SummaryError as e:
            # 退路：这几轮先移出窗口，摘要不更新；原文还在数据库里，下一轮再试
            history.summary_error = str(e)
        history.summary_seconds = time.perf_counter() - start

    if summary:
        abstract_numbers, missing_papers = summary_marks(conn, summary, citations)
        messages.append({"role": "developer", "content": render_summary(summary, through, abstract_numbers, missing_papers)})
    if keep and keep[0].turn_index > through + 1:
        # 有几轮既不在摘要里、也不在窗口里（摘要失败或只是预览），让模型知道它们存在
        messages.append(
            {
                "role": "developer",
                "content": f"第 {through + 1}–{keep[0].turn_index - 1} 轮的内容暂时没有放进上下文，需要时可以用 read_turns 读原文。",
            }
        )
    history.window_turns = [turn.turn_index for turn in keep]
    history.recent_questions = [turn.question for turn in keep]
    requirements = sorted(summary.get("requirements", []) if summary else [], key=lambda r: r["turn"])
    history.requirement_texts = memory_texts + [r["text"] for r in requirements]
    for turn in keep:
        # 数据库里存的是用户的原始输入，其中的【k】是显示编号，换回内部编号
        question = to_internal(turn.question, mapping)
        # 只给用户消息标轮次：给助手消息也标的话，模型容易模仿，在自己的回答开头也写上"[第 n 轮]"
        messages.append({"role": "user", "content": f"[第 {turn.turn_index} 轮] {question}"})
        messages.append({"role": "assistant", "content": turn.answer})
    if keep and keep[-1].citations:
        text, history.cited_numbers = format_cited(keep[-1])
        messages.append({"role": "developer", "content": text})
    return history


if __name__ == "__main__":
    # 预览某个对话下一轮会拼出的上下文（不调用模型、不压缩），看看模型实际看到了什么
    # 用法：uv run python context.py [对话 id]，不给 id 表示新对话
    load_dotenv()
    conversation_id = UUID(sys.argv[1]) if len(sys.argv) > 1 else None
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        if conversation_id:
            mapping = display_mapping(load_answers(conn, conversation_id))
            citations = load_citations(conn, conversation_id)
        else:
            mapping, citations = {}, Citations()
        history = build_history(conn, None, conversation_id, mapping, citations, compress=False)
    print(f"对话 {conversation_id}：下一轮是第 {history.turn_index} 轮，当前问题前面有 {len(history.messages)} 条消息")
    for message in history.messages:
        print(f"\n{'─' * 10} {message['role']} · {count_tokens(message['content'])} 词元 {'─' * 10}")
        print(message["content"])
