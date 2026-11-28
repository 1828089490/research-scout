"""tools.py 里 read_turns 的纯逻辑测试：选哪几轮、怎么排版、长度上限。不调用模型、不连数据库。

用法：uv run python tests/test_read_turns.py
"""

import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import READ_TURNS_MAX_COUNT, ConversationInfo, ToolError, format_turns, pick_turns, run_read_turns  # noqa: E402

passed = 0


def check(name: str, ok: bool, detail="") -> None:
    global passed
    if not ok:
        print(f"✗ {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"✓ {name}")


def source(title: str, content: str) -> dict:
    return {"chunk_id": 1, "arxiv_id": "2305.06983", "title": title, "section": "3.2.1 Confidence", "link": None, "content": content}


# 当前是第 9 轮；第 7、8 轮还在窗口里
info = ConversationInfo(uuid4(), 9, {7, 8}, {6: 1, 7: 2})

# 1. 选哪几轮
p = pick_turns([2], info)
check("压进摘要的轮次可以读", p["to_read"] == [2] and not p["in_window"] and not p["missing"], p)
p = pick_turns([8, 2, 2], info)
check("去重、排序；窗口里的轮次单独分出来（只读引用的原文）", p["to_read"] == [2] and p["in_window"] == [8], p)
p = pick_turns([0, 9, 15, 3], info)
check("第 0 轮、当前轮、以后的轮次都算不存在", p["to_read"] == [3] and p["missing"] == [0, 9, 15], p)
p = pick_turns([1, 2, 3, 4, 5], info)
check(f"一次最多读 {READ_TURNS_MAX_COUNT} 轮，多的记下来", p["to_read"] == [1, 2, 3] and p["over_limit"] == [4, 5], p)
p = pick_turns([2, 3, 7, 8], info)
check("窗口里的轮次也算进一次的上限", p["to_read"] == [2, 3] and p["in_window"] == [7] and p["over_limit"] == [8], p)

# 1b. 窗口里的轮次：问答不重复，只给引用的原文；原文已在上下文里的编号（上一轮的）不给
rows = [
    (7, "q7", "a7【5】【6】", {"5": source("FLARE", "five"), "6": source("FLARE", "six")}),
    (8, "q8", "a8【9】", {"9": source("FLARE", "nine")}),
    (3, "q3", "a3", {}),
]
r = format_turns(rows, {}, window_turns={7, 8}, skip_numbers={6, 9})
t7, t8, t3 = r["turns"]
check("窗口里的轮次不带问答", "question" not in t7 and "answer" not in t7, t7)
check("窗口里的轮次带上不在上下文里的原文", [x["citation"] for x in t7["sources"]] == [5], t7)
check("原文全在上下文里时说明，不给原文", t8["sources"] == [] and "都已经在上面" in t8["note"], t8)
check("窗口外的轮次照常带问答", t3["question"] == "q3" and t3["answer"] == "a3", t3)

# 2. 排版：问题里用户写的显示编号【2】换回内部编号【7】，回答原样
rows = [(2, "【2】说的阈值是多少？", "θ 越大越常检索【7】。", {"7": source("FLARE", "If any token has probability below θ, retrieve.")})]
r = format_turns(rows, info.mapping)
check("问题里的显示编号换回内部编号", r["turns"][0]["question"] == "【7】说的阈值是多少？", r)
check("回答原样返回", r["turns"][0]["answer"] == "θ 越大越常检索【7】。", r)
check("带上被引用块的原文和原编号", r["turns"][0]["sources"][0]["citation"] == 7 and "θ" in r["turns"][0]["sources"][0]["content"], r)
check("论文写成 标题 (编号)", r["turns"][0]["sources"][0]["paper"] == "FLARE (2305.06983)", r)

# 3. 同一个编号在两轮里都被引用，只放一次
rows = [
    (1, "q1", "a1【7】", {"7": source("FLARE", "same chunk")}),
    (2, "q2", "a2【7】", {"7": source("FLARE", "same chunk")}),
]
r = format_turns(rows, {})
check("重复引用的块只放一次", len(r["turns"][0]["sources"]) == 1 and r["turns"][1]["sources"] == [], r)

# 4. 长度上限：问答优先，原文放不下时记下编号；第二轮放不下时记下轮次
long_text = "word " * 600
rows = [
    (1, "q1", "a1【3】【4】", {"3": source("A", long_text), "4": source("A", long_text)}),
    (2, "q2", long_text * 3, {}),
]
r = format_turns(rows, {}, budget=1000)
check("超出上限的原文记下编号", "omitted_sources" in r and "4" in r["omitted_sources"], r.get("omitted_sources"))
check("超出上限的轮次记下来", [t["turn"] for t in r["turns"]] == [1] and "2" in r.get("omitted_turns", ""), r.get("omitted_turns"))
r = format_turns([(5, "q", long_text * 3, {})], {}, budget=100)
check("第一轮再长也至少返回问答", [t["turn"] for t in r["turns"]] == [5], r)


# 5. 入口检查：新对话、全是不存在的轮次，直接报错交还模型（不碰数据库）
class Ctx:
    conversation = None
    conn = None


try:
    run_read_turns(Ctx(), [1])
    check("新对话报错", False)
except ToolError as e:
    check("新对话报错", "第 1 轮" in str(e), e)

class FakeConn:
    # 只认 run_read_turns 的那一条查询：按轮次号返回假数据
    def __init__(self, rows):
        self.rows = rows

    def execute(self, sql, params):
        wanted = set(params[1])
        self.result = [row for row in self.rows if row[0] in wanted]
        return self

    def fetchall(self):
        return self.result


Ctx.conversation = info
try:
    run_read_turns(Ctx(), [20])
    check("轮次全不存在时报错并给出范围", False)
except ToolError as e:
    check("轮次全不存在时报错并给出范围", "第 1–8 轮" in str(e), e)

class Citations:
    returned_this_turn: set = set()


Ctx.citations = Citations()
Ctx.conversation = ConversationInfo(uuid4(), 9, {7, 8}, {}, cited_in_context={9})
Ctx.conn = FakeConn([(7, "q7", "a7【5】", {"5": source("FLARE", "five")}), (8, "q8", "a8【9】", {"9": source("FLARE", "nine")})])
r = run_read_turns(Ctx(), [7, 8])
check("要读的都在窗口里：返回第 7 轮引用的原文", [x["citation"] for x in r["turns"][0]["sources"]] == [5], r)
check("返回的原文这一轮可以引用", Citations.returned_this_turn == {5}, Citations.returned_this_turn)

print(f"\n全部 {passed} 项通过")
