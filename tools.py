"""给模型用的工具：工具说明、执行函数、引用编号。

这里不涉及任何 OpenAI 接口的格式：工具说明用通用的 JSON Schema 写，
转换成 Responses API 要求的格式放在 agent.py 里做，以后换模型只需要改那一处。
"""

import inspect
import json
import os
import re
from dataclasses import dataclass

import psycopg
from dotenv import load_dotenv
from openai import OpenAI

from embedder import build_headings, section_path
from search import search_library

READ_SECTION_MAX_TOKENS = 3000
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
    # content 是块的原文：以后的轮次要用（滑动窗口里最近一轮带上被引用的块、read_turns）
    chunk_id: int
    arxiv_id: str
    title: str
    section: str | None
    link: str | None
    content: str


class Citations:
    """给工具返回的每个块分配引用编号。同一个块再次出现时，沿用原来的编号。"""

    def __init__(self, start: int = 1):
        self.next_number = start
        self.sources: dict[int, Source] = {}  # 编号 -> 来源
        self._by_chunk: dict[int, int] = {}  # chunk_id -> 编号

    def number_for(self, source: Source) -> int:
        if source.chunk_id not in self._by_chunk:
            self._by_chunk[source.chunk_id] = self.next_number
            self.sources[self.next_number] = source
            self.next_number += 1
        return self._by_chunk[source.chunk_id]

    def add_known(self, number: int, source: Source) -> None:
        # 装入以前轮次已经分配过的编号
        self.sources[number] = source
        self._by_chunk[source.chunk_id] = number
        self.next_number = max(self.next_number, number + 1)


@dataclass
class ToolContext:
    # 执行工具需要用到的东西。conn 要用 autocommit=True 打开：
    # 否则一条 SQL 出错后整个事务进入失败状态，这一轮后面的查询会全部报错
    conn: psycopg.Connection
    client: OpenAI
    citations: Citations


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
        "在本地论文库里按语义检索论文原文，返回最相关的 5 个块，每块带引用编号。"
        "论文库里的论文都是英文的，query 请用英文写，写成一句完整的问题或陈述，不要堆砌关键词。"
        "已经知道要查哪几篇论文时，把编号填进 arxiv_ids，只在这些论文里搜；否则填 null，搜整个库。"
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
        },
        "required": ["query", "arxiv_ids"],
        "additionalProperties": False,
    },
}


def run_search_library(ctx: ToolContext, query: str, arxiv_ids: list[str] | None) -> dict:
    query = query.strip()
    if not query:
        raise ToolError("query 不能为空")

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

    hits = search_library(ctx.conn, ctx.client, query, arxiv_ids=arxiv_ids or None)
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
        """
        SELECT chunks.id, papers.title, chunks.section, chunks.kind, chunks.content,
               chunks.token_count, papers.html_url || '#' || chunks.anchor AS link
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


# ---------- 工具表和统一入口 ----------

TOOL_SPECS = [SEARCH_LIBRARY, READ_SECTION]
RUNNERS = {
    "search_library": run_search_library,
    "read_section": run_read_section,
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
    from chunker import count_tokens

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
