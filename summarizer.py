"""把滑出窗口的几轮压进对话摘要（D1）：单独调用一次模型，输出固定结构的 JSON，程序校验通过才保存。"""

import json
import logging
import os
import re
import sys
from collections.abc import Callable
from uuid import UUID

import openai
import psycopg
from dotenv import load_dotenv
from openai import OpenAI

from conversations import Turn, load_answers, load_citations, load_summary, load_window_turns
from display import display_mapping, to_internal
from llm import lowest_effort
from tokenizer import count_tokens

logger = logging.getLogger(__name__)

# D1 的上限。长度不靠模型控制（实测它数不准词元，要求"不超过 400 词元"时两次都写到了 500 多），
# 而是由程序在保存前删减：超过上限时，从最早的结论开始删，话题和轮次号保留
SUMMARY_MAX_TOKENS = 1000
# 写摘要不需要多少推理，用这个模型支持的最低推理力度（llm.lowest_effort），减少触发压缩那一轮的等待
SUMMARY_TIMEOUT_SECONDS = 60

# 摘要的固定结构（文档第 4 节）。用 Structured Outputs 的 strict 模式，模型输出一定符合这个结构
SCHEMA = {
    "type": "object",
    "properties": {
        # 用户提出、对之后的回答仍然有效的要求。还在窗口里时模型直接读原文，滑出窗口后靠这里保留
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "turn": {"type": "integer"}},
                "required": ["text", "turn"],
                "additionalProperties": False,
            },
        },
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
        "open_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["requirements", "topics", "papers", "conclusions", "open_questions"],
    "additionalProperties": False,
}

INSTRUCTIONS = """你负责维护一个论文调研对话的摘要。输入是旧摘要（可能为空）和刚滑出上下文窗口的几轮对话，输出合并后的新摘要。

规则：
- 旧摘要里仍然有效的条目都保留，除非被新的对话推翻。留不留看重要性，不看时间早晚。
- 被更正的结论直接替换成正确的说法，不用另外记"更正过"这件事。
- 丢掉寒暄、闲聊和走不通的尝试。不要添加输入里没有的事实。
- 引用编号和轮次号原样保留：结论用到的【n】只写进 citations（只写数字），text 里不要写【n】；轮次号写进 turns 或 turn。
- papers 的 arxiv_id 和 title 只能照抄输入里"引用的来源"给出的论文编号和标题，不要填引用编号。每篇论文只写一条，turns 写所有涉及它的轮次。
- 每轮最多记两三条结论，每条一两句话，只记结论本身；推导过程、公式、图表在哪里这类细节不用记，需要时可以按轮次号去读原文。
- requirements 记用户提出的、对之后的回答仍然有效的要求，比如回答的长度、格式、语言、检索的范围。text 尽量用用户的原话，turn 写用户提出它的那一轮。
- 只针对某一个问题的要求（比如"这次给我一张对比表"），那一轮答完就结束了，不记进 requirements。
- 用户后来取消的要求，从 requirements 里删掉；改了的，换成新的说法，turn 改成最新那一轮。
- requirements 只记用户自己提出的要求，不记助手的建议。
- 每条结论不超过 60 个字，整份摘要尽量控制在 600 字以内：越早的话题写得越粗，最后可以只剩"话题 + 轮次号"。
- 在 arXiv 上找论文的轮次（来源标着"arXiv 摘要"）：话题里写明当时的搜索范围，如"在 arXiv 上找 2024 年以后关于检索时机的论文"；papers 和结论只记回答里引用或推荐的论文，不记搜索结果清单；依据是摘要的结论只写到"这篇论文做了什么"，不要写成方法细节。
- 用简体中文。"""


CITATION_MARK = re.compile(r"【\d+】")
# requirements 必须是用户自己说的：这条要求的"两字片段"至少有这么大比例出现在它标的那一轮用户的问题里。
# 实测：助手在回答末尾的建议被记成要求时只有 0.14（它复述了用户的问题，所以重合的片段不少，但只占它自己的一小部分）；
# 用户原话 1.00，略改写 0.50，改写较多的 0.25。门槛定在两者之间，宁可放过改写得很厉害的真要求，也要拦住助手的话
REQUIREMENT_MIN_COVERAGE = 0.2


class SummaryError(Exception):
    """摘要没能生成：超时、连不上，或两次校验都没通过。调用方走退路，下一轮再试。"""


def char_bigrams(text: str) -> set[str]:
    # 去掉空格和标点后，相邻两个字（或字母、数字）组成的片段；中英文都适用，不需要分词
    chars = re.sub(r"[\W_]+", "", text.lower())
    return {chars[i : i + 2] for i in range(len(chars) - 1)}


def coverage(text: str, source: str) -> float:
    # text 的片段里，有多大比例出现在 source 里
    grams = char_bigrams(text)
    return len(grams & char_bigrams(source)) / len(grams) if grams else 0.0


def drop_unsourced_requirements(summary: dict, questions: dict[int, str]) -> list[dict]:
    """去掉不是用户自己说的 requirements，返回被去掉的条目。

    规则里写了"只记用户自己提出的要求，不记助手的建议"，模型仍可能把助手在回答末尾的"如果你想，我可以……"记成要求；
    记错的要求以后每一轮都会被当成必须遵守的，所以由程序再检查一遍（和长期记忆一样：依据必须来自用户的原话）。
    只检查这一批滑出窗口的轮次：旧摘要里的要求当初压缩时已经检查过，它们那一轮的问题这次也不在输入里。
    """
    kept, dropped = [], []
    for r in summary.get("requirements", []):
        question = questions.get(r["turn"])
        if question is not None and coverage(r["text"], question) < REQUIREMENT_MIN_COVERAGE:
            dropped.append(r)
        else:
            kept.append(r)
    summary["requirements"] = kept
    return dropped


def turns_label(turns: list[int]) -> str:
    return "第 " + "、".join(str(t) for t in sorted(set(turns))) + " 轮"


def render_summary(
    summary: dict,
    through_turn: int,
    abstract_numbers: set[int] | None = None,
    missing_papers: dict[str, bool] | None = None,
) -> str:
    """放进 D1 的文字版。比直接放 JSON 省词元，模型读起来也更顺。

    两种标记由程序根据事实加上，不交给写摘要的模型（它可能漏标）：
    abstract_numbers：来源是 arXiv 摘要的引用编号。引用的来源全是摘要的结论，标"据摘要"，说明依据有多可靠；
    missing_papers：不在论文库里的论文 -> 是否只看过摘要。标"不在论文库"，说明它的正文查不到。
    论文后来加进了库，第二个标记自动消失；那条结论当时的依据仍然只是摘要，第一个标记保留。
    """
    abstract_numbers = abstract_numbers or set()
    missing_papers = missing_papers or {}
    lines = [f"第 1–{through_turn} 轮已经压缩成下面的摘要，括号里是轮次号；需要细节时可以用 read_turns 按轮次号读原文："]
    from_abstract = [c for c in summary["conclusions"] if c["citations"] and set(c["citations"]) <= abstract_numbers]
    if from_abstract or any(p["arxiv_id"] in missing_papers for p in summary["papers"]):
        lines.append("标着“据摘要”的结论只有 arXiv 摘要支撑，细节要读正文；标着“不在论文库”的论文，search_library 和 read_section 查不到它的正文。")
    # 以前存的摘要没有 requirements 这一项，用 get 兼容
    if summary.get("requirements"):
        lines.append("用户的要求（之后的回答都要遵守）：")
        lines += [f"- {r['text']}（第 {r['turn']} 轮）" for r in summary["requirements"]]
    if summary["topics"]:
        lines.append("话题：")
        lines += [f"- {t['title']}（{turns_label(t['turns'])}）" for t in summary["topics"]]
    if summary["papers"]:
        lines.append("涉及的论文：")
        for p in summary["papers"]:
            mark = ""
            if p["arxiv_id"] in missing_papers:
                mark = "；不在论文库，只看过摘要" if missing_papers[p["arxiv_id"]] else "；不在论文库"
            lines.append(f"- {p['arxiv_id']} {p['title']}（{turns_label(p['turns'])}{mark}）")
    if summary["conclusions"]:
        lines.append("结论：")
        for c in summary["conclusions"]:
            marks = "".join(f"【{n}】" for n in c["citations"])
            basis = "，据摘要" if c in from_abstract else ""
            lines.append(f"- {c['text']}{marks}（第 {c['turn']} 轮{basis}）")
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


def merge_papers(entries: list[dict], titles: dict[str, str]) -> list[dict]:
    # 同一篇论文只留一条，标题由程序按论文编号填写，轮次号合并。
    # 模型常把"论文 · 章节"当成不同条目各写一条，换成论文标题后就重复了（实测 3 篇论文写了 10 条，占掉摘要上限的三成）
    merged: dict[str, dict] = {}
    for p in entries:
        entry = merged.setdefault(p["arxiv_id"], {"arxiv_id": p["arxiv_id"], "title": titles[p["arxiv_id"]], "turns": []})
        entry["turns"] = sorted(set(entry["turns"]) | set(p["turns"]))
    return list(merged.values())


def summary_tokens(summary: dict, through_turn: int) -> int:
    return count_tokens(render_summary(summary, through_turn))


def fit_to_budget(summary: dict, through_turn: int) -> dict:
    # 超过 D1 上限时，从最早的结论开始一条条删，直到放得下。话题和轮次号都还在，
    # 模型仍然知道那几轮聊过什么、需要时去哪几轮读原文。这就是"越早越粗"由程序来保证
    conclusions = sorted(summary["conclusions"], key=lambda c: c["turn"])
    while conclusions and summary_tokens(summary | {"conclusions": conclusions}, through_turn) > SUMMARY_MAX_TOKENS:
        conclusions.pop(0)
    fitted = summary | {"conclusions": conclusions}
    # 结论删光了还超：剩下的要求、话题、论文、未解决的问题现在不再删减，照常保存（上限是我们自己的预算，
    # 超一些只是多花词元）。打警告是为了真发生时能知道，再决定要不要做下一步的删减
    tokens = summary_tokens(fitted, through_turn)
    if tokens > SUMMARY_MAX_TOKENS:
        logger.warning("摘要删光结论后仍有 %d 词元，超过上限 %d（第 1–%d 轮）", tokens, SUMMARY_MAX_TOKENS, through_turn)
    return fitted


def validate(summary: dict, valid_numbers: set[int], max_turn: int, papers: dict[str, str]) -> list[str]:
    # 结构由 strict 模式保证，这里检查结构保证不了的内容。长度不在这里查，由 fit_to_budget 处理
    problems = []
    turn_refs = (
        [x["turn"] for x in summary.get("requirements", [])]
        + [t for x in summary["topics"] for t in x["turns"]]
        + [t for x in summary["papers"] for t in x["turns"]]
        + [x["turn"] for x in summary["conclusions"]]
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
                reasoning={"effort": lowest_effort(os.environ["OPENAI_MODEL"])},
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
            # 标题由程序按论文编号填写（模型照抄时容易把章节名也抄进去），同一篇论文合并成一条
            summary["papers"] = merge_papers(summary["papers"], papers)
            # 编号只放在 citations 里，渲染时统一加在句末；模型若在正文里也写了，去掉，免得出现两遍
            for conclusion in summary["conclusions"]:
                conclusion["text"] = CITATION_MARK.sub("", conclusion["text"]).strip()
            # 不是用户说的要求直接去掉（不重试：重试多花几秒，而且去掉这一条不影响摘要其余部分），记日志以便发现误删
            dropped = drop_unsourced_requirements(summary, {t.turn_index: t.question for t in turns})
            for r in dropped:
                logger.warning("摘要里的要求不是用户说的，已去掉（第 %d 轮）：%s", r["turn"], r["text"])
            return fit_to_budget(summary, max_turn)
    raise SummaryError("两次校验都没通过：" + "；".join(problems))


if __name__ == "__main__":
    # 排查用：模拟下一次压缩，把已存的摘要和还没压缩的轮次（到第 k 轮为止）合并一次，
    # 打印每次尝试的输出和校验结果。和真实压缩走同一条路，但不写数据库
    # 用法：uv run python summarizer.py <对话 id> <k>
    load_dotenv()
    conversation_id, through = UUID(sys.argv[1]), int(sys.argv[2])

    def show(attempt: int, output: str, problems: list[str]) -> None:
        print(f"\n{'─' * 10} 第 {attempt} 次尝试：{count_tokens(output)} 词元 {'─' * 10}\n{output}")
        print("校验：" + ("通过" if not problems else "；".join(problems)))

    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        # 已经压进摘要的轮次不在 load_window_turns 里，所以旧摘要必须一起传进去，否则那几轮就丢了
        old_summary, done = load_summary(conn, conversation_id)
        turns = [t for t in reversed(load_window_turns(conn, conversation_id)) if t.turn_index <= through]
        mapping = display_mapping(load_answers(conn, conversation_id))
        valid_numbers = set(load_citations(conn, conversation_id).sources)
    if not turns:
        sys.exit(f"第 {through} 轮之前都已经压进摘要了（摘要覆盖到第 {done} 轮）")
    if old_summary:
        print(f"{'─' * 10} 已存的旧摘要 {'─' * 10}\n{render_summary(old_summary, done)}\n")
    print(
        f"把第 {turns[0].turn_index}–{through} 轮合并进摘要，原文共 {sum(t.tokens for t in turns)} 词元，"
        f"摘要上限 {SUMMARY_MAX_TOKENS} 词元"
    )
    try:
        summary = summarize(OpenAI(), old_summary, turns, mapping, valid_numbers, on_attempt=show)
        print(f"\n{'─' * 10} 最终保存的摘要：{summary_tokens(summary, through)} 词元 {'─' * 10}")
        print(render_summary(summary, through))
    except SummaryError as e:
        print(f"\n最终失败：{e}")
