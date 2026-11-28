"""评测工具本身的测试：程序检查、计费、arXiv 回放。不连网、不连数据库、不调用模型。

用法：uv run python tests/test_eval_harness.py
检查写错了，评测结果就是错的，所以先在假数据上确认每个检查判得对。
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

import httpx  # noqa: E402

import arxiv_client  # noqa: E402
from arxiv_replay import Replay  # noqa: E402
from checks import answer_chars, check_chain, check_state, check_turn, year_of  # noqa: E402
from judge import split_sentences, with_scope  # noqa: E402
from meter import cost, parse_usage, price_for  # noqa: E402

passed = 0


def check(name: str, ok: bool, detail="") -> None:
    global passed
    if not ok:
        print(f"✗ {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"✓ {name}")


def call(name: str, **args) -> dict:
    return {"step": 1, "name": name, "arguments": json.dumps(args, ensure_ascii=False), "error": None}


turn = {
    "calls": [
        call("search_library", query="How does FLARE decide when to retrieve?", arxiv_ids=["2305.06983"], year_from=None, year_to=None),
        call("read_section", arxiv_id="2305.06983", section="9"),
    ],
    "citations": {"1": {"arxiv_id": "2305.06983", "kind": "chunk", "section": "3.2.1"}, "2": {"arxiv_id": "2401.00001", "kind": "abstract", "section": "arXiv 摘要"}},
    "invalid_citations": [],
    "arxiv_requests": [],
    "answer_display": "FLARE 先试写下一句【1】。\n\n| 论文 | 年份 |\n| --- | --- |\n| FLARE | 2023 |",
}


def verdicts(expect: dict) -> list[bool]:
    return [c["ok"] for c in check_turn(turn, expect)]


# 1. 默认的两项：正常完成、引用没编造
check("没写 expect 时只检查引用编号", verdicts({}) == [True])
check("编造的编号判不过", [c["ok"] for c in check_turn({**turn, "invalid_citations": [7]}, {})] == [False])
check("这一轮出错时只报出错", check_turn({"error": "RuntimeError: x"}, {"tools": ["search_library"]})[0]["ok"] is False)

# 2. 工具
check("调用过的工具判过", verdicts({"tools": ["search_library", "read_section"]}) == [True, True, True])
check("没调用的工具判不过", verdicts({"tools": ["add_paper"]})[1] is False)
check("不该调的没调判过", verdicts({"not_tools": ["search_arxiv"]})[1] is True)
check("不该调的调了判不过", verdicts({"not_tools": ["read_section"]})[1] is False)
check("要求不调用工具却调了判不过", verdicts({"no_tool_calls": True})[1] is False)

# 3. 参数
arg = lambda **a: verdicts({"args": [a]})[1]  # noqa: E731
check("arxiv_ids 包含那篇", arg(tool="search_library", field="arxiv_ids", op="contains", value="2305.06983"))
check("arxiv_ids 不包含别的", not arg(tool="search_library", field="arxiv_ids", op="contains", value="2310.11511"))
check("检索语句是英文", arg(tool="search_library", field="query", op="english"))
chinese = {**turn, "calls": [call("search_library", query="FLARE 的阈值", arxiv_ids=[], year_from=None, year_to=None)]}
check("中文检索语句判不过", check_turn(chinese, {"args": [{"tool": "search_library", "field": "query", "op": "english"}]})[1]["ok"] is False)
check("每次最多一篇", arg(tool="search_library", field="arxiv_ids", op="max_len", value=1))
check("year_from 是 null", arg(tool="search_library", field="year_from", op="absent_or_null"))
check("year_from 不等于 2024", not arg(tool="search_library", field="year_from", op="equals", value=2024))
check("没调用的工具，参数检查判不过", not arg(tool="add_paper", field="arxiv_ids", op="contains", value="x"))

# 4. 引用、年份、arXiv 请求、字数、格式
check("引用了 FLARE 的正文块", verdicts({"cites": [{"arxiv_id": "2305.06983", "kind": "chunk"}]})[1])
check("没有引用 FLARE 的摘要", not verdicts({"cites": [{"arxiv_id": "2305.06983", "kind": "abstract"}]})[1])
check("编号年份：2305 -> 2023，旧编号 -> 1999", year_of("2305.06983") == 2023 and year_of("hep-th/9901001") == 1999)
check("引用里有 2023 年的论文，'2024 年以后'判不过", not verdicts({"cited_years": {"from": 2024}})[1])
check("'2023 年以后'判过", verdicts({"cited_years": {"from": 2023}})[1])
check("没有 arXiv 请求", verdicts({"no_arxiv_requests": True})[1])
check("有 arXiv 请求判不过", check_turn({**turn, "arxiv_requests": ["x"]}, {"no_arxiv_requests": True})[1]["ok"] is False)
check("字数不算引用标记和空白", answer_chars("先试写【1】 下一句\n") == 6)
check("找到 Markdown 表格", verdicts({"format": "table"})[1])
check("没有表格判不过", check_turn({**turn, "answer_display": "没有表格"}, {"format": "table"})[1]["ok"] is False)

# 5. 表的状态
state = {"memories": ["回答用中文"], "papers_added": ["2510.22344"]}
check("记忆条数对", check_state(state, {"memories_count": 1})[0]["ok"])
check("加进库的论文对", check_state(state, {"papers_added": ["2510.22344"]})[0]["ok"])
check("多加了论文判不过", not check_state({**state, "papers_added": ["2510.22344", "x"]}, {"papers_added": ["2510.22344"]})[0]["ok"])

# 6. 计费
check("带日期后缀的型号按前缀找到价格", price_for("gpt-6.1-sol-2026-09-30") == (2.0, 0.1, 10.0))
check("不认识的型号返回 None", price_for("o9") is None and cost("o9", 1, 0, 1) is None)
c = parse_usage("responses", {"model": "gpt-6.1-sol", "usage": {"input_tokens": 10000, "input_tokens_details": {"cached_tokens": 6000}, "output_tokens": 800}})
check("命中缓存的部分按缓存价", abs(c.usd - (4000 * 2 + 6000 * 0.1 + 800 * 10) / 1e6) < 1e-12, c)
e = parse_usage("embeddings", {"model": "text-embedding-3-small", "usage": {"prompt_tokens": 1000}})
check("向量化按 prompt_tokens 计费", abs(e.usd - 1000 * 0.02 / 1e6) < 1e-12, e)

# 7. arXiv 回放：第一次录制，第二次不发请求；非 API 请求照常转给原来的函数；所有请求都计数
sent = []


def fake_get(url, params=None, timeout=30):
    sent.append(url)
    return httpx.Response(200, content=b"<feed/>", request=httpx.Request("GET", url))


original = arxiv_client._get
arxiv_client._get = fake_get
try:
    with tempfile.TemporaryDirectory() as tmp:
        replay = Replay(Path(tmp) / "arxiv.json")
        replay.install()
        r1 = arxiv_client._get(arxiv_client.ARXIV_API_URL, {"id_list": "2305.06983"})
        r2 = arxiv_client._get(arxiv_client.ARXIV_API_URL, {"id_list": "2305.06983"})
        check("第二次从存档回放，没有真的发请求", len(sent) == 1 and r2.content == b"<feed/>" and r1.status_code == 200, sent)
        again = Replay(Path(tmp) / "arxiv.json", record=False)
        check("存档写进了文件，新的回放对象也能用", len(again.entries) == 1)
        arxiv_client._get(arxiv_client.HTML_SOURCES[0].format(arxiv_id="2305.06983", version=""))
        check("下载请求不回放，照常发出", len(sent) == 2)
        check("三个请求都记了数", len(replay.requests) == 3)
        replay.uninstall()
        check("卸下后恢复原来的函数", arxiv_client._get is fake_get)
        strict = Replay(Path(tmp) / "arxiv.json", record=False)
        strict.install()
        try:
            arxiv_client._get(arxiv_client.ARXIV_API_URL, {"id_list": "9999.99999"})
            check("不录制时，存档里没有的请求报错", False)
        except RuntimeError:
            check("不录制时，存档里没有的请求报错", True)
        strict.uninstall()
finally:
    arxiv_client._get = original

# 8. B、C 类用到的检查
mem = {"memories": ["回答用英文", "只关心 2024 年以后的论文"], "papers_added": [],
       "summaries": [{"through_turn": 2, "summary": {"requirements": [{"text": "回答控制在 500 字以内", "turn": 2}]}}]}
check("记忆同时包含一组关键词", check_state(mem, {"memories_contains": [["2024", "论文"]]})[0]["ok"])
check("关键词分在两条记忆里不算", not check_state(mem, {"memories_contains": [["英文", "2024"]]})[0]["ok"])
check("不该有的记忆没有", check_state(mem, {"memories_not_contains": ["中文"]})[0]["ok"])
check("摘要的要求：关键词和轮次都对", check_state(mem, {"summary_requirement": [{"keywords": ["500"], "turn": 2}]})[0]["ok"])
check("摘要的要求：轮次不对判不过", not check_state(mem, {"summary_requirement": [{"keywords": ["500"], "turn": 1}]})[0]["ok"])
check("摘要的要求里不该有旧要求", check_state(mem, {"summary_no_requirement": ["200"]})[0]["ok"])
check("写出了摘要", check_state(mem, {"summary_written": True})[0]["ok"])
turns = [{"compressed_turns": []}, {"compressed_turns": [1, 2], "summary_error": None}]
check("有一轮触发了压缩", all(c["ok"] for c in check_chain(turns, {"compressed": True})))
check("没有触发压缩判不过", not check_chain([{"compressed_turns": []}], {"compressed": True})[0]["ok"])
ctx_turn = {**turn, "context_messages": [{"role": "developer", "content": "关于用户的长期信息（来自以前的对话）……\n1. 回答用中文"}]}
check("上下文里有记忆", check_turn(ctx_turn, {"context_contains": "关于用户的长期信息"})[1]["ok"])
check("上下文里没有摘要判不过", not check_turn(ctx_turn, {"context_contains": "已经压缩成下面的摘要"})[1]["ok"])

# 9. 评委前的切句：程序做，切错了评委判的就是错的句子
answer = "**FLARE 先试写下一句。** 低于阈值就检索。【1】\n\n**何时检索？** 都达到阈值就接受。【2】\n\n| 论文 | 年份 |\n|---|---|\n| ORPO【3】 | 2024 |\n可以打开联网搜索。"
sents = split_sentences(answer)
check("加粗标记不会把句子切成两半", sents[0] == "FLARE 先试写下一句。", sents)
check("句号后面的引用挂回前一句", sents[1] == "低于阈值就检索。【1】", sents)
check("问句小标题跳过", not any("何时检索" in x for x in sents), sents)
check("表头跳过，表格的一行算一句", "| ORPO【3】 | 2024 |" in sents and not any("论文 | 年份" in x for x in sents), sents)
check("句号后的右引号不单独成句", split_sentences("它不是一个“引用头。”而是一组组件【1】。") == ["它不是一个“引用头。”而是一组组件【1】。"],
      split_sentences("它不是一个“引用头。”而是一组组件【1】。"))
scope = with_scope(answer)
check("同一段里没挂引用的句子继承后面的引用", scope[0][:3] == ("FLARE 先试写下一句。", ["1"], True), scope)
check("不在带引用的段落里的句子没有编号", scope[-1][:3] == ("可以打开联网搜索。", [], False), scope)
check("上下文带上了上一段", "ORPO" in scope[-1][3] and "可以打开联网搜索" in scope[-1][3], scope[-1][3])

print(f"\n全部通过（{passed} 项）")
