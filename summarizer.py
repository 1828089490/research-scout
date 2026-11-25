"""把滑出窗口的几轮压进对话摘要（D1）：单独调用一次模型，输出固定结构的 JSON，程序校验通过才保存。"""

import json
import os
import re
import sys
from collections.abc import Callable
from uuid import UUID

import openai
import psycopg
from dotenv import load_dotenv
from openai import OpenAI

from conversations import ENCODING, Turn, load_answers, load_citations, load_window_turns
from display import display_mapping, to_internal

# D1 的上限。长度不靠模型控制（实测它数不准词元，要求"不超过 400 词元"时两次都写到了 500 多），
# 而是由程序在保存前删减：超过上限时，从最早的结论开始删，话题和轮次号保留
SUMMARY_MAX_TOKENS = 1000
# 写摘要不需要多少推理，用最低的推理力度，减少触发压缩那一轮的等待
SUMMARY_EFFORT = "minimal"
SUMMARY_TIMEOUT_SECONDS = 60

# 摘要的固定结构（文档第 4 节）。用 Structured Outputs 的 strict 模式，模型输出一定符合这个结构
SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"title": {"type": "string"}, "turns": {"type": "array", "items": {"type": "integer"}}},
                "required": ["title", "turns"],
                "additionalProperties": False,
            },
        },
        "papers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "arxiv_id": {"type": "string"},
                    "title": {"type": "string"},
                    "turns": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["arxiv_id", "title", "turns"],
                "additionalProperties": False,
            },
        },
        "conclusions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "integer"}},
                    "turn": {"type": "integer"},
                },
                "required": ["text", "citations", "turn"],
                "additionalProperties": False,
            },
        },
        "corrections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"turn": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["turn", "text"],
                "additionalProperties": False,
            },
        },
        "open_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["topics", "papers", "conclusions", "corrections", "open_questions"],
    "additionalProperties": False,
}

INSTRUCTIONS = """你负责维护一个论文调研对话的摘要。输入是旧摘要（可能为空）和刚滑出上下文窗口的几轮对话，输出合并后的新摘要。

规则：
- 旧摘要里仍然有效的条目都保留，除非被新的对话推翻。留不留看重要性，不看时间早晚。
- 被更正的结论直接替换成正确的说法，并把"更正"这件事记进 corrections。
- 丢掉寒暄、闲聊和走不通的尝试。不要添加输入里没有的事实。
- 引用编号和轮次号原样保留：结论用到的【n】只写进 citations（只写数字），text 里不要写【n】；轮次号写进 turns 或 turn。
- papers 的 arxiv_id 和 title 只能照抄输入里"引用的来源"给出的论文编号和标题，不要填引用编号。
- 每轮最多记两三条结论，每条一两句话，只记结论本身；推导过程、公式、图表在哪里这类细节不用记，需要时可以按轮次号去读原文。
- 用户提出的要求和约束不用写进摘要，它们另有地方保存。
- 每条结论不超过 60 个字，整份摘要尽量控制在 600 字以内：越早的话题写得越粗，最后可以只剩"话题 + 轮次号"。
- 用简体中文。"""


CITATION_MARK = re.compile(r"【\d+】")


class SummaryError(Exception):
    """摘要没能生成：超时、连不上，或两次校验都没通过。调用方走退路，下一轮再试。"""


def turns_label(turns: list[int]) -> str:
    return "第 " + "、".join(str(t) for t in sorted(set(turns))) + " 轮"


def render_summary(summary: dict, through_turn: int) -> str:
    # 放进 D1 的文字版。比直接放 JSON 省词元，模型读起来也更顺
    lines = [f"第 1–{through_turn} 轮已经压缩成下面的摘要，括号里是轮次号："]
    if summary["topics"]:
        lines.append("话题：")
        lines += [f"- {t['title']}（{turns_label(t['turns'])}）" for t in summary["topics"]]
    if summary["papers"]:
        lines.append("涉及的论文：")
        lines += [f"- {p['arxiv_id']} {p['title']}（{turns_label(p['turns'])}）" for p in summary["papers"]]
    if summary["conclusions"]:
        lines.append("结论：")
        for c in summary["conclusions"]:
            marks = "".join(f"【{n}】" for n in c["citations"])
            lines.append(f"- {c['text']}{marks}（第 {c['turn']} 轮）")
    if summary["corrections"]:
        lines.append("更正：")
        lines += [f"- 第 {c['turn']} 轮：{c['text']}" for c in summary["corrections"]]
    if summary["open_questions"]:
        lines.append("还没解决的问题：")
        lines += [f"- {q}" for q in summary["open_questions"]]
    return "\n".join(lines)


def format_turns(turns: list[Turn], mapping: dict[int, int]) -> str:
    # 用户问题里的【k】是显示编号，先换回内部编号，和回答里的编号保持一致。
    # 每轮附上引用的来源（编号 -> 论文和章节）：回答里只有【n】，不附上的话，模型不知道每个编号是哪篇论文
    parts = []
    for t in turns:
        sources = "\n".join(
            f"【{n}】{s['arxiv_id']} {s['title']} · {s['section']}"
            for n, s in sorted(t.citations.items(), key=lambda item: int(item[0]))
        )
        parts.append(
            f"第 {t.turn_index} 轮\n用户：{to_internal(t.question, mapping)}\n助手：{t.answer}\n"
            f"引用的来源：\n{sources or '（无）'}"
        )
    return "\n\n".join(parts)


def known_papers(old_summary: dict | None, turns: list[Turn]) -> dict[str, str]:
    # 摘要里允许出现的论文 {编号: 标题}：这几轮引用过的，加上旧摘要里已有的
    papers = {p["arxiv_id"]: p["title"] for p in old_summary["papers"]} if old_summary else {}
    papers |= {s["arxiv_id"]: s["title"] for t in turns for s in t.citations.values()}
    return papers


def summary_tokens(summary: dict, through_turn: int) -> int:
    return len(ENCODING.encode(render_summary(summary, through_turn)))


def fit_to_budget(summary: dict, through_turn: int) -> dict:
    # 超过 D1 上限时，从最早的结论开始一条条删，直到放得下。话题和轮次号都还在，
    # 模型仍然知道那几轮聊过什么、需要时去哪几轮读原文。这就是"越早越粗"由程序来保证
    conclusions = sorted(summary["conclusions"], key=lambda c: c["turn"])
    while conclusions and summary_tokens(summary | {"conclusions": conclusions}, through_turn) > SUMMARY_MAX_TOKENS:
        conclusions.pop(0)
    return summary | {"conclusions": conclusions}


def validate(summary: dict, valid_numbers: set[int], max_turn: int, papers: dict[str, str]) -> list[str]:
    # 结构由 strict 模式保证，这里检查结构保证不了的内容。长度不在这里查，由 fit_to_budget 处理
    problems = []
    turn_refs = (
        [t for x in summary["topics"] for t in x["turns"]]
        + [t for x in summary["papers"] for t in x["turns"]]
        + [x["turn"] for x in summary["conclusions"]]
        + [x["turn"] for x in summary["corrections"]]
    )
    bad_turns = sorted({t for t in turn_refs if not 1 <= t <= max_turn})
    if bad_turns:
        problems.append(f"轮次号 {bad_turns} 超出了已压缩的范围 1–{max_turn}")
    bad_numbers = sorted({n for x in summary["conclusions"] for n in x["citations"] if n not in valid_numbers})
    if bad_numbers:
        problems.append(f"引用编号 {bad_numbers} 在这个对话里不存在")
    bad_papers = sorted({p["arxiv_id"] for p in summary["papers"] if p["arxiv_id"] not in papers})
    if bad_papers:
        problems.append(f"papers 里的 {bad_papers} 不是引用来源里的论文编号")
    return problems


def summarize(
    client: OpenAI,
    old_summary: dict | None,
    turns: list[Turn],
    mapping: dict[int, int],
    valid_numbers: set[int],
    on_attempt: Callable[[int, str, list[str]], None] | None = None,
) -> dict:
    """把旧摘要和 turns（从旧到新）合并成新摘要。校验不通过就带着问题重试一次，仍不通过抛 SummaryError。

    on_attempt：排查问题用，每次尝试后被调用，参数是（第几次，模型的原始输出，校验发现的问题）。
    """
    max_turn = turns[-1].turn_index
    papers = known_papers(old_summary, turns)
    old = json.dumps(old_summary, ensure_ascii=False) if old_summary else "（还没有摘要）"
    base = f"旧摘要：\n{old}\n\n刚滑出窗口的对话：\n{format_turns(turns, mapping)}"

    problems: list[str] = []
    for attempt in range(1, 3):
        content = base
        if problems:
            content += "\n\n上一次的输出有这些问题，请改正：\n- " + "\n- ".join(problems)
        try:
            response = client.responses.create(
                model=os.environ["OPENAI_MODEL"],
                instructions=INSTRUCTIONS,
                input=[{"role": "user", "content": content}],
                reasoning={"effort": SUMMARY_EFFORT},
                store=False,
                text={"format": {"type": "json_schema", "name": "conversation_summary", "schema": SCHEMA, "strict": True}},
                timeout=SUMMARY_TIMEOUT_SECONDS,
            )
        except (openai.APITimeoutError, openai.APIConnectionError) as e:
            # 网络问题走退路；密钥失效这类错误不在这里捕获，直接报出来
            raise SummaryError(f"调用模型失败：{type(e).__name__}") from e
        try:
            summary = json.loads(response.output_text)
        except json.JSONDecodeError:
            problems = [f"输出不是完整的 JSON（status = {response.status}）"]
            if on_attempt:
                on_attempt(attempt, response.output_text, problems)
            continue
        problems = validate(summary, valid_numbers, max_turn, papers)
        if on_attempt:
            on_attempt(attempt, render_summary(summary, max_turn), problems)
        if not problems:
            # 标题由程序按论文编号填写：模型照抄时容易把章节名也抄进去
            for paper in summary["papers"]:
                paper["title"] = papers[paper["arxiv_id"]]
            # 编号只放在 citations 里，渲染时统一加在句末；模型若在正文里也写了，去掉，免得出现两遍
            for conclusion in summary["conclusions"]:
                conclusion["text"] = CITATION_MARK.sub("", conclusion["text"]).strip()
            return fit_to_budget(summary, max_turn)
    raise SummaryError("两次校验都没通过：" + "；".join(problems))


if __name__ == "__main__":
    # 排查用：对某个对话的第 1–k 轮试做一次摘要，打印每次尝试的输出和校验结果。不写数据库
    # 用法：uv run python summarizer.py <对话 id> <k>
    load_dotenv()
    conversation_id, through = UUID(sys.argv[1]), int(sys.argv[2])

    def show(attempt: int, output: str, problems: list[str]) -> None:
        print(f"\n{'─' * 10} 第 {attempt} 次尝试：{len(ENCODING.encode(output))} 词元 {'─' * 10}\n{output}")
        print("校验：" + ("通过" if not problems else "；".join(problems)))

    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        turns = [t for t in reversed(load_window_turns(conn, conversation_id)) if t.turn_index <= through]
        mapping = display_mapping(load_answers(conn, conversation_id))
        valid_numbers = set(load_citations(conn, conversation_id).sources)
    print(f"压缩第 1–{through} 轮，原文共 {sum(t.tokens for t in turns)} 词元，摘要上限 {SUMMARY_MAX_TOKENS} 词元")
    try:
        summary = summarize(OpenAI(), None, turns, mapping, valid_numbers, on_attempt=show)
        print(f"\n{'─' * 10} 最终保存的摘要：{summary_tokens(summary, through)} 词元 {'─' * 10}")
        print(render_summary(summary, through))
    except SummaryError as e:
        print(f"\n最终失败：{e}")
