"""search_arxiv：查询语法、轮流取、摘要的引用编号、给前端的卡片、出错处理。不连网、不连数据库。

用法：uv run python tests/test_search_arxiv.py
真去 arXiv 搜、模型怎么用这个工具，用 chat.py 实测。
"""

import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402

import tools  # noqa: E402
from arxiv_client import build_search_query  # noqa: E402
from tools import SEARCH_ARXIV, Citations, Source, ToolContext, ToolError, author_text, execute_tool, round_robin  # noqa: E402

passed = 0


def check(name: str, ok: bool, detail="") -> None:
    global passed
    if not ok:
        print(f"✗ {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"✓ {name}")


def paper(arxiv_id: str, year: int = 2024, authors: int = 2) -> dict:
    return {
        "arxiv_id": arxiv_id,
        "title": f"Paper {arxiv_id}",
        "authors": [f"Author {i}" for i in range(authors)],
        "abstract": f"Abstract of {arxiv_id}.",
        "published_at": datetime(year, 5, 1),
    }


# 1. 工具说明：strict 模式要求每个参数都必填
props = SEARCH_ARXIV["parameters"]["properties"]
check("三个参数都是必填", set(SEARCH_ARXIV["parameters"]["required"]) == {"queries", "year_from", "year_to"})
check("queries 是字符串数组", props["queries"]["type"] == "array" and props["queries"]["items"]["type"] == "string")

# 2. 拼查询语法
check("每个词都要出现", build_search_query("retrieval augmented generation") == "all:retrieval AND all:augmented AND all:generation")
check("连字符拆成两个词", build_search_query("long-context RAG") == "all:long AND all:context AND all:RAG")
check("运算符当关键词时去掉", build_search_query("retrieval AND OR generation") == "all:retrieval AND all:generation")
check("没有英文关键词时返回 None", build_search_query("检索 增强") is None)
check(
    "年份范围",
    build_search_query("rag", 2023, 2024) == "all:rag AND submittedDate:[202301010000 TO 202412312359]",
)
check("只有起始年", build_search_query("rag", 2023, None).endswith("submittedDate:[202301010000 TO 210012312359]"))

# 3. 轮流取
a = [paper("A1"), paper("A2"), paper("A3")]
b = [paper("B1"), paper("A1"), paper("B3")]
order = [p["arxiv_id"] for p in round_robin([a, b], 10)]
check("先取每组第 1 篇，再取第 2 篇，按编号去重", order == ["A1", "B1", "A2", "A3", "B3"], order)
check("取满上限就停", [p["arxiv_id"] for p in round_robin([a, b], 3)] == ["A1", "B1", "A2"])
check("作者超过 3 位时加 et al.", author_text(["a", "b", "c", "d"]) == "a, b, c et al." and author_text(["a"]) == "a")

# 4. 摘要的引用编号：和块区分开，同一篇的摘要再出现时沿用原编号
citations = Citations()
chunk = Source(7, "2305.06983", "FLARE", "3 Method", None, "text")
abstract = Source(None, "2305.06983", "FLARE", "arXiv 摘要", "https://arxiv.org/abs/2305.06983", "abs", kind="abstract")
n1, n2 = citations.number_for(chunk), citations.number_for(abstract)
check("同一篇论文的块和摘要是不同的来源", n1 != n2)
check("同一篇的摘要再出现，沿用原编号", citations.number_for(Source(None, "2305.06983", "FLARE", "arXiv 摘要", None, "abs", kind="abstract")) == n2)
old_snapshot = {k: v for k, v in asdict(chunk).items() if k != "kind"}
check("以前存的快照没有 kind 字段，装回来默认是块", Source(**old_snapshot).kind == "chunk")
check("快照里存下了 kind", asdict(abstract)["kind"] == "abstract")

# 5. 执行：换掉真正的 arXiv 请求和数据库查询
responses: dict[str, object] = {}


def fake_search(query: str, max_results: int = 10):
    for key, value in responses.items():
        if key in query:
            if isinstance(value, Exception):
                raise value
            return value
    return []


tools.search_arxiv = fake_search
tools.ready_papers = lambda conn, ids: {i: "t" for i in ids if i == "B1"}  # 只有 B1 在库里


def run(**args) -> dict:
    return json.loads(execute_tool(ctx, "search_arxiv", json.dumps(args)))


ctx = ToolContext(None, None, Citations(), web_search=True)
responses = {"all:alpha": a, "all:beta": b}
r = run(queries=["alpha", "beta"], year_from=None, year_to=None)
ids = [x["arxiv_id"] for x in r["results"]]
check("两组结果轮流合并", ids == ["A1", "B1", "A2", "A3", "B3"], ids)
check("每篇带引用编号", all(isinstance(x["citation"], int) for x in r["results"]))
check("in_library 标出已在库里的论文", [x["in_library"] for x in r["results"]] == [False, True, False, False, False])
check("卡片交给前端：不带引用编号，带链接", len(ctx.arxiv_results) == 5 and "citation" not in ctx.arxiv_results[0]
      and ctx.arxiv_results[0]["link"] == "https://arxiv.org/abs/A1")
first_number = r["results"][0]["citation"]
r = run(queries=["alpha"], year_from=None, year_to=None)
check("再搜一次：卡片不重复，编号沿用", len(ctx.arxiv_results) == 5 and r["results"][0]["citation"] == first_number)

ctx = ToolContext(None, None, Citations(), web_search=True)
responses = {"all:alpha": [paper("A1", 2022), paper("A2", 2024)]}
r = run(queries=["alpha"], year_from=2023, year_to=None)
check("按第一版发表年份再筛一遍", [x["arxiv_id"] for x in r["results"]] == ["A2"])
r = run(queries=["alpha"], year_from=2025, year_to=None)
check("范围内没有：返回空结果和说明", r["results"] == [] and "2025 年及以后" in r["note"], r)

ctx = ToolContext(None, None, Citations(), web_search=True)
responses = {"all:alpha": a, "all:down": httpx.ConnectError("down")}
r = run(queries=["alpha", "down"], year_from=None, year_to=None)
check("一组失败：其余照常返回，并说明哪组失败", len(r["results"]) == 3 and "失败" in r["failed"][0], r.get("failed"))
r = run(queries=["down"], year_from=None, year_to=None)
check("全部失败：作为错误交还模型", "error" in r and "只根据论文库回答" in r["error"], r)
r = run(queries=["检索增强"], year_from=None, year_to=None)
check("中文关键词：交还模型，提示用英文", "error" in r and "英文" in r["error"], r)
r = run(queries=["  ", ""], year_from=None, year_to=None)
check("queries 为空：交还模型", "error" in r)
r = run(queries=["alpha", "b1", "b2", "b3"], year_from=None, year_to=None)
check("超过 3 组：只搜前 3 组，并说明", "over_limit" in r and "b3" in r["over_limit"])
r = run(queries=["alpha"], year_from=2025, year_to=2023)
check("年份范围不对：交还模型", "error" in r)

ctx = ToolContext(None, None, Citations())  # 没打开联网搜索
r = run(queries=["alpha"], year_from=None, year_to=None)
check("没打开联网搜索：交还模型，不去 arXiv", "error" in r and "联网搜索" in r["error"] and ctx.arxiv_results == [], r)

print(f"\n全部通过（{passed} 项）")
