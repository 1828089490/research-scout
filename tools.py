"""给模型用的工具：工具说明、执行函数、引用编号。

这里不涉及任何 OpenAI 接口的格式：工具说明用通用的 JSON Schema 写，
转换成 Responses API 要求的格式放在 agent.py 里做，以后换模型只需要改那一处。
"""

import inspect
import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from uuid import UUID

import httpx
import psycopg
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

from arxiv_client import build_search_query, search_arxiv
from display import to_internal
from embedder import build_headings, section_path
from memory import update_memory
from search import LINK_SQL, count_papers_in_years, search_library

READ_SECTION_MAX_TOKENS = 3000
READ_TURNS_MAX_TOKENS = 3000
READ_TURNS_MAX_COUNT = 3  # 一次最多读几轮
# 和 conversations.py 一样用 cl100k_base 估算词元（这里不能直接 import conversations：它反过来 import 本文件）
ENCODING = tiktoken.get_encoding("cl100k_base")
# 章节编号：数字（3、3.2.1）或附录字母（A、B.1），后面必须是空格或结尾，
# 所以 "Abstract"、"References" 不会被当成附录编号
SECTION_NUMBER = re.compile(r"^([A-Z]|\d+)(\.\d+)*(?= |$)")


class ToolError(Exception):
    """模型自己能改正的错误：参数不对、论文不在库里、章节不存在。

    这类错误的内容会作为工具结果返回给模型，让它换个参数重试。
    其他异常（数据库连不上、OpenAI 密钥失效）模型解决不了，不在这里捕获，交给上层处理。
    """


@dataclass
class Source:
    # 一个引用编号指向的来源；link 是给前端的跳转链接，不发给模型。
    # content 是原文：以后的轮次要用（滑动窗口里最近一轮带上被引用的块、read_turns）
    chunk_id: int | None  # 摘要没有对应的块，是 None
    arxiv_id: str
    title: str
    section: str | None
    link: str | None
    content: str
    # chunk：论文库里的一个块；abstract：search_arxiv 返回的 arXiv 摘要，论文不一定在库里。
    # 有默认值，以前存进数据库的快照没有这个字段，装回来时照样能用
    kind: str = "chunk"

    @property
    def key(self) -> str:
        # 判断"是不是同一个来源"：同一个块、或者同一篇论文的摘要，再出现时沿用原来的编号
        return f"abstract:{self.arxiv_id}" if self.kind == "abstract" else f"chunk:{self.chunk_id}"


class Citations:
    """给工具返回的每个来源（块或摘要）分配引用编号。同一个来源再次出现时，沿用原来的编号。"""

    def __init__(self, start: int = 1):
        self.next_number = start
        self.sources: dict[int, Source] = {}  # 编号 -> 来源
        self._by_key: dict[str, int] = {}  # Source.key -> 编号
        # 这一轮工具返回过原文的编号（编号表每轮从数据库重新装入，所以只记这一轮的）；回答检查要用
        self.returned_this_turn: set[int] = set()

    def number_for(self, source: Source) -> int:
        if source.key not in self._by_key:
            self._by_key[source.key] = self.next_number
            self.sources[self.next_number] = source
            self.next_number += 1
        number = self._by_key[source.key]
        self.returned_this_turn.add(number)
        return number

    def add_known(self, number: int, source: Source) -> None:
        # 装入以前轮次已经分配过的编号
        self.sources[number] = source
        self._by_key[source.key] = number
        self.next_number = max(self.next_number, number + 1)


@dataclass
class ConversationInfo:
    # read_turns 要知道的对话信息；新对话（第 1 轮）没有这些，ToolContext 里是 None
    id: UUID
    current_turn: int  # 当前是第几轮
    window_turns: set[int] = field(default_factory=set)  # 问答原文已经在上下文里的轮次（D2 窗口）
    mapping: dict[int, int] = field(default_factory=dict)  # 内部编号 -> 显示编号，把用户问题里的【k】换回内部编号
    # 原文已经放进上下文的引用编号（D2 区"上一轮回答引用的原文"）。窗口里其他轮次引用的原文不在上下文里
    cited_in_context: set[int] = field(default_factory=set)


@dataclass
class ToolContext:
    # 执行工具需要用到的东西。conn 要用 autocommit=True 打开：
    # 否则一条 SQL 出错后整个事务进入失败状态，这一轮后面的查询会全部报错
    conn: psycopg.Connection
    client: OpenAI
    citations: Citations
    conversation: ConversationInfo | None = None
    # 这个对话最近几条用户的原话（含这一轮的问题），update_memory 判断时只看这些
    user_messages: list[str] = field(default_factory=list)
    # search_arxiv 搜到的论文，由程序直接交给前端显示成卡片（不经过模型）；一轮里搜几次都累积在这里
    arxiv_results: list[dict] = field(default_factory=list)
    # 前端的"联网搜索"开关。关着时 search_arxiv、add_paper 根本不在工具列表里（agent.py）；这里再兜一层
    web_search: bool = False
    # 这一轮已经用 add_paper 处理过的论文（含失败的）：每轮最多 ADD_PAPER_MAX_PER_TURN 篇
    papers_attempted: list[str] = field(default_factory=list)


def normalize_arxiv_id(arxiv_id: str) -> str:
    # 模型有时会写成 "arXiv:2305.06983v2"，库里存的是 "2305.06983"
    arxiv_id = re.sub(r"^arxiv:", "", arxiv_id.strip(), flags=re.IGNORECASE)
    return re.sub(r"v\d+$", "", arxiv_id)


def paper_label(title: str, arxiv_id: str) -> str:
    return f"{title} ({arxiv_id})"


def ready_papers(conn: psycopg.Connection, arxiv_ids: list[str]) -> dict[str, str]:
    # 返回 {arxiv_id: 标题}，只包含已经处理完成（ready）的论文
    rows = conn.execute(
        "SELECT arxiv_id, title FROM papers WHERE arxiv_id = ANY(%s) AND ingest_status = 'ready'",
        (arxiv_ids,),
    ).fetchall()
    return dict(rows)


def load_headings(conn: psycopg.Connection, arxiv_ids: list[str]) -> dict[str, dict[str, str]]:
    # 每篇论文的章节表，用来把 "3.2.1 xxx" 补全成 "3 FLARE > 3.2 Direct FLARE > 3.2.1 xxx"
    rows = conn.execute(
        """
        SELECT DISTINCT papers.arxiv_id, chunks.section
        FROM chunks
        JOIN papers ON papers.id = chunks.paper_id
        WHERE papers.arxiv_id = ANY(%s)
        """,
        (arxiv_ids,),
    ).fetchall()
    sections: dict[str, list[str | None]] = {}
    for arxiv_id, section in rows:
        sections.setdefault(arxiv_id, []).append(section)
    return {arxiv_id: build_headings(secs) for arxiv_id, secs in sections.items()}


# ---------- search_library ----------

SEARCH_LIBRARY = {
    "name": "search_library",
    "description": (
        "在本地论文库里按语义检索论文原文，返回最相关的 5 个块，每块带引用编号。只能查到论文里的内容，查不到我们对话里说过的话。"
        "论文库里的论文都是英文的，query 请用英文写，写成一句完整的问题或陈述，不要堆砌关键词。"
        "已经知道要查哪几篇论文时，把编号填进 arxiv_ids，只在这些论文里搜；否则填 null，搜整个库。"
        "用户提过发表时间的范围（如“只看 2023 年以后的”）时，用 year_from、year_to 限定，含首尾两年；没提就填 null。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "一句完整的英文问题或陈述，如 How does FLARE decide when to retrieve?"},
            "arxiv_ids": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": '只在这些论文里搜，如 ["2305.06983"]；不限定就填 null',
            },
            "year_from": {"type": ["integer", "null"], "description": "只搜这一年及以后发表的论文，如 2023；不限定就填 null"},
            "year_to": {"type": ["integer", "null"], "description": "只搜这一年及以前发表的论文，如 2024；不限定就填 null"},
        },
        "required": ["query", "arxiv_ids", "year_from", "year_to"],
        "additionalProperties": False,
    },
}


def check_years(year_from: int | None, year_to: int | None) -> None:
    for year in (year_from, year_to):
        if year is not None and not 1990 <= year <= 2100:
            raise ToolError(f"年份 {year} 不对，要填四位数的年份，如 2023")
    if year_from is not None and year_to is not None and year_from > year_to:
        raise ToolError(f"year_from（{year_from}）不能大于 year_to（{year_to}）")


def year_range_text(year_from: int | None, year_to: int | None) -> str:
    if year_from is not None and year_to is not None:
        return f"{year_from} 年" if year_from == year_to else f"{year_from}–{year_to} 年"
    if year_from is not None:
        return f"{year_from} 年及以后"
    return f"{year_to} 年及以前"


def run_search_library(
    ctx: ToolContext, query: str, arxiv_ids: list[str] | None, year_from: int | None = None, year_to: int | None = None
) -> dict:
    query = query.strip()
    if not query:
        raise ToolError("query 不能为空")
    check_years(year_from, year_to)

    result = {}
    if arxiv_ids:
        arxiv_ids = list(dict.fromkeys(normalize_arxiv_id(a) for a in arxiv_ids))
        ready = ready_papers(ctx.conn, arxiv_ids)
        missing = [a for a in arxiv_ids if a not in ready]
        if not ready:
            raise ToolError(f"这些论文不在论文库里：{', '.join(missing)}")
        if missing:
            # 部分不在库里：照常搜其余的论文，同时告诉模型哪些没搜到
            result["missing"] = missing
        arxiv_ids = list(ready)

    hits = search_library(ctx.conn, ctx.client, query, arxiv_ids=arxiv_ids or None, year_from=year_from, year_to=year_to)
    if not hits and (year_from is not None or year_to is not None):
        # 范围内没搜到不算错误：告诉模型范围内有几篇，让它决定换个说法再搜，还是如实告诉用户
        years = year_range_text(year_from, year_to)
        result["note"] = (
            f"{years}发表的论文里没有找到相关段落（论文库里这个范围内共有 {count_papers_in_years(ctx.conn, year_from, year_to)} 篇）。"
            "如果用户点名要看范围外的论文，可以去掉年份限制再搜。"
        )
    headings = load_headings(ctx.conn, list({h.arxiv_id for h in hits}))
    result["results"] = [
        {
            "citation": ctx.citations.number_for(Source(h.chunk_id, h.arxiv_id, h.title, h.section, h.link, h.content)),
            "paper": paper_label(h.title, h.arxiv_id),
            "section": section_path(h.section, headings.get(h.arxiv_id, {})),
            "kind": h.kind,
            "content": h.content,
        }
        for h in hits
    ]
    return result


# ---------- search_arxiv ----------

SEARCH_ARXIV_MAX_QUERIES = 3  # arXiv 每 3 秒只能请求一次，一组关键词就要多等约 3 秒
SEARCH_ARXIV_MAX_RESULTS = 10  # 一篇摘要约 200 个英文单词，10 篇约 3,000 词元
ARXIV_ABS_URL = "https://arxiv.org/abs/{arxiv_id}"

SEARCH_ARXIV = {
    "name": "search_arxiv",
    "description": (
        "去 arXiv 上搜论文，返回最多 10 篇的标题、作者、年份和摘要，每篇带引用编号。"
        "论文库里查不到相关内容，或者用户要找库里没有的论文时使用。"
        "搜到的论文会由程序以卡片的形式直接显示给用户，回答里不用逐篇列出，只说哪几篇和问题相关、为什么。"
        "arXiv 按关键词匹配，不懂语义：queries 每组写 2–5 个英文关键词，不要写成句子；每个词都必须出现，词越多结果越少。"
        f"想从不同角度找时可以写几组，最多 {SEARCH_ARXIV_MAX_QUERIES} 组，每多一组要多等约 3 秒。"
        "用户提过发表时间的范围时，用 year_from、year_to 限定，含首尾两年；没提就填 null。"
        "in_library 为 true 的论文已经在论文库里，要看正文就用 search_library。"
        "摘要只能支撑“这篇论文做了什么”这一层的说法，方法细节要看正文。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "queries": {
                "type": "array",
                "items": {"type": "string"},
                "description": '一到三组英文关键词，如 ["adaptive retrieval timing", "active retrieval generation"]',
            },
            "year_from": {"type": ["integer", "null"], "description": "只要这一年及以后发表的论文，如 2023；不限定就填 null"},
            "year_to": {"type": ["integer", "null"], "description": "只要这一年及以前发表的论文，如 2024；不限定就填 null"},
        },
        "required": ["queries", "year_from", "year_to"],
        "additionalProperties": False,
    },
}


def in_years(year: int, year_from: int | None, year_to: int | None) -> bool:
    return (year_from is None or year >= year_from) and (year_to is None or year <= year_to)


def round_robin(result_lists: list[list[dict]], limit: int) -> list[dict]:
    """几组搜索结果轮流取：先取每组的第 1 篇，再取每组的第 2 篇……按 arxiv_id 去重，取满 limit 篇为止。

    不把第一组排完再排第二组：那样第一组就可能占满名额，其他角度的结果一篇也进不来。
    """
    merged, seen = [], set()
    for i in range(max((len(r) for r in result_lists), default=0)):
        for results in result_lists:
            if i < len(results) and results[i]["arxiv_id"] not in seen:
                seen.add(results[i]["arxiv_id"])
                merged.append(results[i])
                if len(merged) == limit:
                    return merged
    return merged


def author_text(authors: list[str]) -> str:
    return ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")


def run_search_arxiv(ctx: ToolContext, queries: list[str], year_from: int | None = None, year_to: int | None = None) -> dict:
    if not ctx.web_search:
        raise ToolError("用户没有打开联网搜索，不能去 arXiv 搜。只根据论文库回答，并提示用户可以打开联网搜索")
    check_years(year_from, year_to)
    queries = list(dict.fromkeys(q.strip() for q in queries if q.strip()))
    if not queries:
        raise ToolError("queries 不能为空，至少写一组英文关键词")

    result: dict = {}
    if len(queries) > SEARCH_ARXIV_MAX_QUERIES:
        # 能修就修：多出来的不搜，其余照常搜，再告诉模型
        result["over_limit"] = f"一次最多搜 {SEARCH_ARXIV_MAX_QUERIES} 组关键词，{queries[SEARCH_ARXIV_MAX_QUERIES:]} 没有搜"
        queries = queries[:SEARCH_ARXIV_MAX_QUERIES]

    result_lists, failed = [], []
    for query in queries:
        search_query = build_search_query(query, year_from, year_to)
        if search_query is None:
            failed.append(f"{query!r}：没有英文关键词")
            continue
        try:
            papers = search_arxiv(search_query, max_results=SEARCH_ARXIV_MAX_RESULTS)
        except (httpx.HTTPError, ET.ParseError) as e:
            # arXiv 连不上（重试过了）或返回的内容不对。和数据库出错不同，这里有退路：
            # 模型可以只用论文库回答，所以交还模型，不让这一轮失败（Onyx 的 web_search 全部失败时也是交还模型）
            failed.append(f"{query!r}：arXiv 请求失败（{type(e).__name__}）")
            continue
        # submittedDate 按哪个版本算不确定，这里再按第一版的发表时间筛一遍，和 search_library 的口径一致
        result_lists.append([p for p in papers if in_years(p["published_at"].year, year_from, year_to)])

    if not result_lists:
        raise ToolError(
            "这次没能搜 arXiv：" + "；".join(failed) + "。关键词要用英文；如果是 arXiv 请求失败，可以只根据论文库回答，并告诉用户 arXiv 暂时搜不了"
        )
    if failed:
        result["failed"] = failed

    papers = round_robin(result_lists, SEARCH_ARXIV_MAX_RESULTS)
    ready = ready_papers(ctx.conn, [p["arxiv_id"] for p in papers])
    shown = {card["arxiv_id"] for card in ctx.arxiv_results}
    items = []
    for p in papers:
        link = ARXIV_ABS_URL.format(arxiv_id=p["arxiv_id"])
        source = Source(None, p["arxiv_id"], p["title"], "arXiv 摘要", link, p["abstract"], kind="abstract")
        item = {
            "citation": ctx.citations.number_for(source),
            "arxiv_id": p["arxiv_id"],
            "title": p["title"],
            "authors": author_text(p["authors"]),
            "year": p["published_at"].year,
            "in_library": p["arxiv_id"] in ready,
            "abstract": p["abstract"],
        }
        items.append(item)
        if p["arxiv_id"] not in shown:
            # 给前端的卡片：和模型看到的内容一样，只是不要引用编号、要链接
            ctx.arxiv_results.append({k: v for k, v in item.items() if k != "citation"} | {"link": link})
            shown.add(p["arxiv_id"])

    if not items:
        years = f"{year_range_text(year_from, year_to)}发表的" if year_from is not None or year_to is not None else ""
        result["note"] = f"没有搜到{years}论文。可以减少关键词、换个说法再搜。"
    result["results"] = items
    return result


# ---------- add_paper ----------

ADD_PAPER_MAX_PER_TURN = 3  # 实测一篇入库 10–11 秒，3 篇用户要多等 30 多秒（同步还是异步见文档专题 9）
# arXiv 编号：新式 2305.06983，旧式 hep-th/9901001
ARXIV_ID_PATTERN = re.compile(r"^(\d{4}\.\d{4,5}|[a-z\-]+(\.[A-Z]{2})?/\d{7})$")

ADD_PAPER = {
    "name": "add_paper",
    "description": (
        "把 arXiv 上的论文加进论文库：下载、解析、切块、向量化，一篇约 10 秒。加好以后，这一轮就能用 search_library、read_section 查它的正文。"
        "什么时候用：用户要求把某篇论文加进库；或者回答需要论文正文才能说清楚（方法细节、实验设置、具体数字），而这篇只有摘要、不在论文库里。"
        "用户只是想知道有哪些相关论文时，看摘要就够了，不要加。"
        f"每轮最多加 {ADD_PAPER_MAX_PER_TURN} 篇，只加真正需要读正文的。已经在库里的（search_arxiv 结果里 in_library 为 true）不用加。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "arxiv_ids": {"type": "array", "items": {"type": "string"}, "description": '要加入的论文编号，如 ["2510.22344"]'},
        },
        "required": ["arxiv_ids"],
        "additionalProperties": False,
    },
}


def ingest_one(conn: psycopg.Connection, client: OpenAI, arxiv_id: str) -> str:
    # 入库流程和命令行的 library.py 完全一样，这里只是调用它。用到时才导入：
    # 它要加载 PDF、HTML 解析库，只做问答时不用加载；测试时也方便换掉
    from library import add_paper

    return add_paper(conn, client, arxiv_id)


def run_add_paper(ctx: ToolContext, arxiv_ids: list[str]) -> dict:
    if not ctx.web_search:
        # 关着时这个工具不在工具列表里，模型本来调用不到；万一调用了，让它把原因告诉用户
        raise ToolError("用户没有打开联网搜索，不能把论文加进论文库（加入要从 arXiv 下载论文）。请告诉用户：必须先打开联网搜索才能加入")
    ids = list(dict.fromkeys(normalize_arxiv_id(a) for a in arxiv_ids if a.strip()))
    if not ids:
        raise ToolError("arxiv_ids 不能为空")
    room = ADD_PAPER_MAX_PER_TURN - len(ctx.papers_attempted)
    if room <= 0:
        raise ToolError(f"这一轮已经处理过 {ADD_PAPER_MAX_PER_TURN} 篇，不能再加；先用已加入的论文回答，需要的话下一轮再加")

    result: dict = {}
    if len(ids) > room:
        result["over_limit"] = f"每轮最多 {ADD_PAPER_MAX_PER_TURN} 篇，{ids[room:]} 没有加，需要的话下一轮再加"
        ids = ids[:room]
    papers = []
    for arxiv_id in ids:
        ctx.papers_attempted.append(arxiv_id)
        if not ARXIV_ID_PATTERN.match(arxiv_id):
            papers.append({"arxiv_id": arxiv_id, "in_library": False, "result": "编号格式不对，应该像 2305.06983"})
            continue
        try:
            message = ingest_one(ctx.conn, ctx.client, arxiv_id)
        except (httpx.HTTPError, ET.ParseError) as e:
            # 下载失败（重试过了）：其他论文照常加，告诉模型哪篇没加上
            message = f"从 arXiv 下载失败（{type(e).__name__}）"
        # 其他异常（数据库断开、OpenAI 密钥失效）不在这里捕获：模型解决不了，这一轮失败
        papers.append({"arxiv_id": arxiv_id, "in_library": False, "result": message})
    # 成没成功不看提示文字，直接查库：处理完成（ready）的才算在库里
    ready = ready_papers(ctx.conn, [p["arxiv_id"] for p in papers])
    for p in papers:
        p["in_library"] = p["arxiv_id"] in ready
        if p["in_library"]:
            p["title"] = ready[p["arxiv_id"]]
    result["papers"] = papers
    if any(p["in_library"] for p in papers):
        result["next"] = "已在库里的论文现在可以用 search_library（arxiv_ids 填它的编号）或 read_section 查正文"
    return result


# ---------- read_section ----------

READ_SECTION = {
    "name": "read_section",
    "description": (
        "读论文库里某篇论文的一整节（包括它下面的所有小节），按块返回，每块带引用编号，最多约 3,000 词元。"
        "适合在 search_library 找到相关段落以后，需要完整上下文时使用。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "arxiv_id": {"type": "string", "description": "论文编号，如 2305.06983"},
            "section": {
                "type": "string",
                "description": '章节编号（如 "3.2"，附录如 "A"），或没有编号的章节名（如 "Abstract"、"References"）',
            },
        },
        "required": ["arxiv_id", "section"],
        "additionalProperties": False,
    },
}


def section_number_of(text: str) -> str | None:
    match = SECTION_NUMBER.match(text.strip())
    return match.group(0) if match else None


def section_name_of(text: str) -> str:
    # "1 Introduction" -> "introduction"，用来匹配模型只写了章节名的情况
    return SECTION_NUMBER.sub("", text.strip()).strip().lower()


def in_section(chunk_section: str | None, wanted: str) -> bool:
    if chunk_section is None:
        return False
    wanted_number = section_number_of(wanted)
    if wanted_number:
        number = section_number_of(chunk_section)
        # 读 3.2 时也要包含 3.2.1、3.2.2 这些小节；但 3.20 不算 3.2 的小节
        return number is not None and (number == wanted_number or number.startswith(wanted_number + "."))
    return section_name_of(chunk_section) == section_name_of(wanted)


def run_read_section(ctx: ToolContext, arxiv_id: str, section: str) -> dict:
    arxiv_id = normalize_arxiv_id(arxiv_id)
    # 一篇论文最多几百个块，全部取出来在 Python 里筛选，比在 SQL 里写章节匹配简单
    rows = ctx.conn.execute(
        f"""
        SELECT chunks.id, papers.title, chunks.section, chunks.kind, chunks.content,
               chunks.token_count, {LINK_SQL} AS link
        FROM chunks
        JOIN papers ON papers.id = chunks.paper_id
        WHERE papers.arxiv_id = %s AND papers.ingest_status = 'ready'
        ORDER BY chunks.chunk_index
        """,
        (arxiv_id,),
    ).fetchall()
    if not rows:
        raise ToolError(f"论文 {arxiv_id} 不在论文库里")

    title = rows[0][1]
    matched = [row for row in rows if in_section(row[2], section)]
    if not matched:
        # 把这篇论文有哪些章节告诉模型，让它换个写法重试
        available = list(dict.fromkeys(row[2] for row in rows if row[2]))
        raise ToolError(f"论文 {arxiv_id} 里没有章节 {section!r}。已有的章节：{'; '.join(available)}")

    headings = build_headings([row[2] for row in rows])
    chunks = []
    used_tokens = 0
    for chunk_id, _, chunk_section, kind, content, token_count, link in matched:
        if chunks and used_tokens + token_count > READ_SECTION_MAX_TOKENS:
            break
        used_tokens += token_count
        chunks.append(
            {
                "citation": ctx.citations.number_for(Source(chunk_id, arxiv_id, title, chunk_section, link, content)),
                "section": section_path(chunk_section, headings),
                "kind": kind,
                "content": content,
            }
        )

    result = {"paper": paper_label(title, arxiv_id), "chunks": chunks}
    if len(chunks) < len(matched):
        result["truncated"] = (
            f"这一节太长，只返回了前 {len(chunks)} 块（共 {len(matched)} 块）；如果它有小节，可以改读小节"
        )
    return result


# ---------- read_turns ----------

READ_TURNS = {
    "name": "read_turns",
    "description": (
        "读这个对话早期轮次的原文：用户当时的问题、当时的回答，以及回答引用的块的原文（编号沿用，可以继续引用）。"
        "对话本身的内容（你之前给过的表格、列表、结论，用户之前问过什么）只存在于对话记录里，论文库里查不到，要用这个工具读。"
        "压进摘要的轮次只剩要点：先在摘要里找到相关的轮次号再读；拿不准是哪一轮时，可以一次读几轮候选。"
        "还在上面对话里的轮次，问答不重复返回，只返回当时引用的原文（上面已经给出的除外）。"
        f"一次最多 {READ_TURNS_MAX_COUNT} 轮，最多约 {READ_TURNS_MAX_TOKENS:,} 词元。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "turns": {"type": "array", "items": {"type": "integer"}, "description": "要读的轮次号，如 [2] 或 [1, 3]"},
        },
        "required": ["turns"],
        "additionalProperties": False,
    },
}


def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


def pick_turns(requested: list[int], info: ConversationInfo) -> dict:
    """决定读哪几轮。返回 to_read（整轮读：问答 + 引用的原文）、in_window（问答已在窗口里，只读引用的原文）、
    missing（不存在）、over_limit（超出一次的上限）。

    以前的假设是"在窗口里 = 原文在上下文里"，对问答成立，对被引用的原文不成立：
    窗口里只有问答文字，引用的原文只给了上一轮的。所以窗口里的轮次也要能读，只是不重复问答。
    """
    wanted = sorted(set(requested))
    exists = [t for t in wanted if 1 <= t < info.current_turn]
    picked = exists[:READ_TURNS_MAX_COUNT]
    return {
        "to_read": [t for t in picked if t not in info.window_turns],
        "in_window": [t for t in picked if t in info.window_turns],
        "missing": [t for t in wanted if t not in exists],
        "over_limit": exists[READ_TURNS_MAX_COUNT:],
    }


def format_turns(
    rows: list[tuple],
    mapping: dict[int, int],
    budget: int = READ_TURNS_MAX_TOKENS,
    window_turns: set[int] = frozenset(),
    skip_numbers: set[int] = frozenset(),
) -> dict:
    """rows：[(轮次号, 问题, 回答, 引用快照)]，按轮次从早到晚。先放问答，再在剩余预算里放被引用来源的原文。

    window_turns 里的轮次问答已经在上下文里，不重复，只放引用的原文；skip_numbers 是原文已经在上下文里的编号。
    """
    turns, used, omitted_turns = [], 0, []
    for turn_index, question, answer, _ in rows:
        if turn_index in window_turns:
            turns.append({"turn": turn_index, "note": "这一轮的问答已经在上面的对话里，这里只返回当时引用的原文", "sources": []})
            continue
        # 数据库里存的是用户的原始输入，其中的【k】是显示编号，换回内部编号；回答里本来就是内部编号
        item = {"turn": turn_index, "question": to_internal(question, mapping), "answer": answer, "sources": []}
        size = count_tokens(item["question"]) + count_tokens(answer)
        if turns and used + size > budget:
            omitted_turns.append(turn_index)
            continue
        turns.append(item)
        used += size

    # 被引用来源的原文：同一个编号在几轮里都被引用时只放一次；已经在上下文里的不放；放不下的记下编号
    seen, omitted_sources = set(skip_numbers), []
    citations_of = {turn_index: citations for turn_index, _, _, citations in rows}
    for item in turns:
        if item["turn"] in window_turns:
            if not citations_of[item["turn"]]:
                item["note"] = "这一轮的问答已经在上面的对话里，这一轮没有引用任何来源"
            elif all(int(n) in skip_numbers for n in citations_of[item["turn"]]):
                item["note"] = "这一轮的问答和引用的原文都已经在上面的上下文里"
        for number, source in sorted(citations_of[item["turn"]].items(), key=lambda kv: int(kv[0])):
            number = int(number)
            if number in seen:
                continue
            seen.add(number)
            entry = {
                "citation": number,
                "paper": paper_label(source["title"], source["arxiv_id"]),
                "section": source["section"],
                "content": source["content"],
            }
            size = count_tokens(entry["content"])
            if used + size > budget:
                omitted_sources.append(number)
                continue
            item["sources"].append(entry)
            used += size

    result = {"turns": turns}
    if omitted_turns:
        result["omitted_turns"] = f"超出长度上限，第 {'、'.join(map(str, omitted_turns))} 轮没有读，需要时单独再读"
    if omitted_sources:
        result["omitted_sources"] = f"编号 {'、'.join(map(str, omitted_sources))} 的原文超出长度上限，没有放进来"
    return result


def run_read_turns(ctx: ToolContext, turns: list[int]) -> dict:
    info = ctx.conversation
    if info is None or info.current_turn <= 1:
        raise ToolError("这是对话的第 1 轮，还没有以前的轮次可读")
    if not turns:
        raise ToolError("turns 不能为空")

    picked = pick_turns(turns, info)
    if not picked["to_read"] and not picked["in_window"]:
        raise ToolError(f"没有第 {'、'.join(map(str, picked['missing']))} 轮。这个对话目前有第 1–{info.current_turn - 1} 轮")

    rows = ctx.conn.execute(
        """
        SELECT turn_index, question, answer, citations FROM turns
        WHERE conversation_id = %s AND turn_index = ANY(%s)
        ORDER BY turn_index
        """,
        (info.id, picked["to_read"] + picked["in_window"]),
    ).fetchall()
    result = format_turns(
        rows, info.mapping, window_turns=set(picked["in_window"]), skip_numbers=info.cited_in_context
    )
    # read_turns 返回了这些编号的原文，这一轮可以引用
    ctx.citations.returned_this_turn.update(s["citation"] for item in result["turns"] for s in item["sources"])
    # 能修就修：多读的、不存在的，都照常处理其余的，再告诉模型
    if picked["missing"]:
        result["missing"] = f"没有第 {'、'.join(map(str, picked['missing']))} 轮"
    if picked["over_limit"]:
        result["over_limit"] = (
            f"一次最多读 {READ_TURNS_MAX_COUNT} 轮，第 {'、'.join(map(str, picked['over_limit']))} 轮没有读，需要时再读"
        )
    return result


UPDATE_MEMORY = {
    "name": "update_memory",
    "description": (
        "把关于用户本人、以后的对话也用得上的信息记进长期记忆，以后每次对话都会放进上下文（“关于用户的长期信息”）。"
        "该调用：用户提到自己的研究方向、身份、背景；用户用“以后”“一直”等说出偏好（回答的语言、详略、格式、关注的范围），而且没说只限这次对话；"
        "用户纠正或撤销以前的长期偏好（如“以后不用只看 2023 年以后的了”）。用户这一轮主要在问别的问题时也要调用，可以和检索放在同一步。"
        "不该调用：只针对这一个问题的要求；用户说明只在这次对话里有效的要求；论文里的内容；你自己的推断。"
        "工具会对照用户的原话决定新增、替换、删除还是不记，并告诉你结果；之后照常回答用户的问题。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "note": {
                "type": "string",
                "description": "要记住或要改的信息，一句话，尽量用用户的原话，如“用户的研究方向是 RAG 的检索时机”“用户撤销了只看 2023 年以后论文的要求”",
            },
        },
        "required": ["note"],
        "additionalProperties": False,
    },
}


def run_update_memory(ctx: ToolContext, note: str) -> dict:
    return update_memory(ctx.conn, ctx.client, ctx.user_messages, note)


# ---------- 工具表和统一入口 ----------

TOOL_SPECS = [SEARCH_LIBRARY, SEARCH_ARXIV, ADD_PAPER, READ_SECTION, READ_TURNS, UPDATE_MEMORY]
RUNNERS = {
    "search_library": run_search_library,
    "search_arxiv": run_search_arxiv,
    "add_paper": run_add_paper,
    "read_section": run_read_section,
    "read_turns": run_read_turns,
    "update_memory": run_update_memory,
}


def execute_tool(ctx: ToolContext, name: str, arguments: str) -> str:
    """执行模型发起的一次工具调用。arguments 是模型给出的 JSON 文本，返回值是发回给模型的 JSON 文本。"""
    try:
        runner = RUNNERS.get(name)
        if runner is None:
            raise ToolError(f"没有叫 {name} 的工具")
        # 先检查参数能不能对上函数签名，对不上就告诉模型，而不是让程序崩掉
        try:
            bound = inspect.signature(runner).bind(ctx, **json.loads(arguments))
        except (json.JSONDecodeError, TypeError) as e:
            raise ToolError(f"参数不对：{e}")
        result = runner(*bound.args, **bound.kwargs)
    except ToolError as e:
        result = {"error": str(e)}
    # ensure_ascii=False：中文按原样输出，不转成 \uXXXX，占的词元更少
    return json.dumps(result, ensure_ascii=False)


if __name__ == "__main__":
    # 不经过模型，直接调用工具，看看模型会收到什么
    load_dotenv()
    calls = [
        # 编号带版本号，检验能否自动去掉
        ("search_library", {"query": "How does FLARE decide when to trigger retrieval?", "arxiv_ids": ["2305.06983v2"]}),
        # 3.2 包含 3.2.1、3.2.2；和上一次重复的块应该沿用原来的编号
        ("read_section", {"arxiv_id": "2305.06983", "section": "3.2"}),
        # 章节不存在：应该返回错误和已有章节的列表
        ("read_section", {"arxiv_id": "2305.06983", "section": "9.9"}),
        # 论文不在库里
        ("search_library", {"query": "anything", "arxiv_ids": ["0000.00000"]}),
    ]
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        ctx = ToolContext(conn, OpenAI(), Citations())
        for name, args in calls:
            output = execute_tool(ctx, name, json.dumps(args))
            print(f"\n===== {name} {args}  ->  {count_tokens(output)} 词元")
            data = json.loads(output)
            if "error" in data:
                print("错误：", data["error"][:300])
                continue
            for item in data.get("results", data.get("chunks", [])):
                print(f"【{item['citation']}】{item['kind']:<6} {str(item['section'])[:55]:<57} {item['content'][:30]}")
            for key in ("missing", "truncated"):
                if key in data:
                    print(f"{key}：{data[key]}")

        print("\n编号表：")
        for number, source in ctx.citations.sources.items():
            print(f"【{number}】{source.arxiv_id}  chunk {source.chunk_id}  {source.section}")
