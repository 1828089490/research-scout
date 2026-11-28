"""程序检查：只看运行记录（工具调用、参数、引用、arXiv 请求、跑完后表的状态），结果确定，不调用模型。

每个检查返回 {"name": 检查什么, "ok": 过没过, "detail": 没过时的实际情况}。
要点覆盖、引用支持、如实拒答这类语义检查交给 judge.py。用例里怎么写检查项，见 evals/cases/FORMAT.md。
"""

import json
import re

CJK = re.compile(r"[\u3400-\u9fff]")
CITATION_MARK = re.compile(r"【\d+】")


def result(name: str, ok: bool, detail: str = "") -> dict:
    return {"name": name, "ok": bool(ok), "detail": "" if ok else detail}


def year_of(arxiv_id: str) -> int | None:
    # 新编号的前四位是第一版提交的年月（2305.06983 -> 2023 年 5 月）；旧编号如 hep-th/9901001 -> 1999
    match = re.match(r"(\d{2})(\d{2})\.\d{4,5}$", arxiv_id) or re.match(r"[a-z\-]+(?:\.[A-Z]{2})?/(\d{2})(\d{2})\d{3}$", arxiv_id)
    if not match:
        return None
    yy = int(match.group(1))
    return 2000 + yy if yy < 91 else 1900 + yy


def parsed_args(call: dict) -> dict | None:
    try:
        args = json.loads(call["arguments"])
    except (json.JSONDecodeError, TypeError):
        return None
    return args if isinstance(args, dict) else None


def as_list(value) -> list:
    return value if isinstance(value, list) else [value]


def check_arg(calls: list[dict], arg: dict) -> dict:
    """参数检查。op 决定看"至少一次调用"还是"每一次调用"：
    contains、equals：至少一次调用满足（比如 arxiv_ids 里有过 2305.06983）；
    english、max_len、absent_or_null：这个工具的每一次调用都满足（比如检索语句全是英文、每次只填一篇）。"""
    tool, field, op, value = arg["tool"], arg["field"], arg["op"], arg.get("value")
    name = f"{tool}.{field} {op}" + (f" {value}" if value is not None else "")
    relevant = [parsed_args(c) for c in calls if c["name"] == tool]
    if not relevant:
        return result(name, False, f"没有调用 {tool}")
    if any(a is None for a in relevant):
        return result(name, False, "参数不是合法的 JSON")
    values = [a.get(field) for a in relevant]
    if op == "contains":
        ok = any(value in as_list(v or []) for v in values)
    elif op == "equals":
        ok = any(v == value for v in values)
    elif op == "english":
        ok = all(not CJK.search(str(item)) for v in values for item in as_list(v))
    elif op == "max_len":
        ok = all(len(as_list(v or [])) <= value for v in values)
    elif op == "absent_or_null":
        ok = all(v in (None, [], "") for v in values)
    else:
        raise ValueError(f"不认识的参数检查 op：{op}")
    return result(name, ok, f"实际：{json.dumps(values, ensure_ascii=False)}")


def answer_chars(answer: str) -> int:
    return len(re.sub(r"\s", "", CITATION_MARK.sub("", answer)))


def describe_citations(citations: dict) -> str:
    return "；".join(f"【{n}】{s['arxiv_id']} {s['kind']} {s.get('section') or ''}" for n, s in citations.items()) or "无"


def check_turn(turn: dict, expect: dict) -> list[dict]:
    if turn.get("error"):
        return [result("这一轮正常完成", False, turn["error"])]
    calls = turn["calls"]
    names = [c["name"] for c in calls]
    checks = [result("引用编号都是工具返回过的", not turn["invalid_citations"], f"编造的编号：{turn['invalid_citations']}")]

    for tool in expect.get("tools", []):
        checks.append(result(f"调用了 {tool}", tool in names, f"实际调用：{names or '无'}"))
    for tool in expect.get("not_tools", []):
        checks.append(result(f"没有调用 {tool}", tool not in names, f"实际调用：{names}"))
    if expect.get("no_tool_calls"):
        checks.append(result("没有调用任何工具", not names, f"实际调用：{names}"))
    for arg in expect.get("args", []):
        checks.append(check_arg(calls, arg))

    citations = turn["citations"]
    for cite in expect.get("cites", []):
        # 例：{"arxiv_id": "2305.06983", "kind": "chunk"} = 至少有一个引用是这篇论文的正文块
        ok = any(all(src.get(k) == v for k, v in cite.items()) for src in citations.values())
        checks.append(result(f"引用了 {json.dumps(cite, ensure_ascii=False)}", ok, describe_citations(citations)))
    if "cited_years" in expect:
        low, high = expect["cited_years"].get("from"), expect["cited_years"].get("to")
        years = {s["arxiv_id"]: year_of(s["arxiv_id"]) for s in citations.values()}
        bad = [a for a, y in years.items() if y is None or (low and y < low) or (high and y > high)]
        checks.append(result(f"引用的论文都在 {low or ''}–{high or ''} 年", citations and not bad, f"不在范围内：{bad or '没有引用'}"))
    if expect.get("no_arxiv_requests"):
        checks.append(result("没有发出 arXiv 请求", not turn["arxiv_requests"], f"{len(turn['arxiv_requests'])} 个请求"))
    if "max_chars" in expect:
        n = answer_chars(turn["answer_display"])
        checks.append(result(f"回答不超过 {expect['max_chars']} 字", n <= expect["max_chars"], f"实际 {n} 字"))
    if "context_contains" in expect:
        # 这一轮模型看到的上下文里有这段字：C 类用它检查"摘要被读回""记忆出现在新对话里"
        text = expect["context_contains"]
        found = any(text in (m.get("content") or "") for m in turn.get("context_messages") or [] if isinstance(m.get("content"), str))
        checks.append(result(f"上下文里有“{text}”", found, "这一轮的上下文里没有"))
    if expect.get("format") == "table":
        checks.append(result("回答里有表格", re.search(r"^\s*\|.*\|\s*$\n^\s*\|[\s:\-|]+\|\s*$", turn["answer_display"], re.M), "没有找到 Markdown 表格"))
    return checks


def check_state(state: dict, expect: dict) -> list[dict]:
    checks = []
    if "memories_count" in expect:
        n = len(state["memories"])
        checks.append(result(f"memories 表有 {expect['memories_count']} 条", n == expect["memories_count"], f"实际 {n} 条：{state['memories']}"))
    for keywords in expect.get("memories_contains", []):
        # 每一项是一组关键词：至少有一条记忆同时包含这组里的每个词
        ok = any(all(k in m for k in keywords) for m in state["memories"])
        checks.append(result(f"有一条记忆包含 {keywords}", ok, f"实际：{state['memories']}"))
    for word in expect.get("memories_not_contains", []):
        checks.append(result(f"没有记忆包含“{word}”", not any(word in m for m in state["memories"]), f"实际：{state['memories']}"))
    requirements = [r for s in state.get("summaries", []) for r in (s["summary"] or {}).get("requirements", [])]
    for want in expect.get("summary_requirement", []):
        ok = any(all(k in r["text"] for k in want["keywords"]) and r["turn"] == want.get("turn", r["turn"]) for r in requirements)
        checks.append(result(f"摘要的要求里有 {want}", ok, f"实际：{requirements}"))
    for word in expect.get("summary_no_requirement", []):
        checks.append(result(f"摘要的要求里没有“{word}”", not any(word in r["text"] for r in requirements), f"实际：{requirements}"))
    if expect.get("summary_written"):
        checks.append(result("写出了摘要", bool(state.get("summaries")), "对话表里没有摘要"))
    if "papers_added" in expect:
        want, got = sorted(expect["papers_added"]), sorted(state["papers_added"])
        checks.append(result(f"加进论文库的论文是 {want}", want == got, f"实际：{got}"))
    return checks


def check_chain(turns: list[dict], expect: dict) -> list[dict]:
    """C 类：整条链路接得上。看的是多轮之间的关系，所以单独放在这里"""
    checks = []
    if expect.get("compressed"):
        hit = [i + 1 for i, t in enumerate(turns) if t.get("compressed_turns")]
        checks.append(result("压缩被触发了", hit, "没有任何一轮触发压缩"))
        checks.append(result("压缩时没有走退路", not any(t.get("summary_error") for t in turns),
                             f"{[t.get('summary_error') for t in turns if t.get('summary_error')]}"))
    return checks
