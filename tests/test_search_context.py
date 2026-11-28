"""联网搜索和上下文：摘要里的两种标记、上一轮原文放进来了哪些编号、开关决定给模型哪些工具。不连网、不连数据库。

用法：uv run python tests/test_search_context.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import context  # noqa: E402
from agent import setup_for  # noqa: E402
from conversations import Turn  # noqa: E402
from summarizer import render_summary  # noqa: E402
from tools import Citations, Source  # noqa: E402

passed = 0


def check(name: str, ok: bool, detail="") -> None:
    global passed
    if not ok:
        print(f"✗ {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"✓ {name}")


summary = {
    "requirements": [],
    "topics": [{"title": "在 arXiv 上找 2024 年以后关于检索时机的论文", "turns": [1]}],
    "papers": [
        {"arxiv_id": "2604.26649", "title": "When to Retrieve During Reasoning", "turns": [1]},
        {"arxiv_id": "2305.06983", "title": "Active Retrieval Augmented Generation", "turns": [2]},
    ],
    "conclusions": [
        {"text": "ReaLM-Retrieve 按推理步骤检测不确定性", "citations": [1], "turn": 1},
        {"text": "FLARE 用临时句子的置信度决定检索", "citations": [6, 7], "turn": 2},
        {"text": "两者都按需检索", "citations": [1, 6], "turn": 2},
    ],
    "open_questions": [],
}

# 1. 摘要的两种标记
text = render_summary(summary, 2, abstract_numbers={1}, missing_papers={"2604.26649": True})
check("只靠摘要的结论标“据摘要”", "ReaLM-Retrieve 按推理步骤检测不确定性【1】（第 1 轮，据摘要）" in text, text)
check("有正文支撑的结论不标", "FLARE 用临时句子的置信度决定检索【6】【7】（第 2 轮）" in text)
check("摘要和正文都有的结论不标", "两者都按需检索【1】【6】（第 2 轮）" in text)
check("不在论文库的论文标出来", "2604.26649 When to Retrieve During Reasoning（第 1 轮；不在论文库，只看过摘要）" in text)
check("在库里的论文不标", "2305.06983 Active Retrieval Augmented Generation（第 2 轮）" in text)
check("有标记时开头说明标记的意思", "标着“据摘要”的结论" in text)
plain = render_summary(summary, 2)
check("不传标记时和以前一样", "据摘要" not in plain and "不在论文库" not in plain, plain)
text = render_summary(summary, 2, abstract_numbers={1}, missing_papers={})
check("论文加进库以后：论文的标记消失，结论的标记保留", "不在论文库" not in text.split("结论：")[0].split("\n", 2)[2]
      and "（第 1 轮，据摘要）" in text, text)


# 2. summary_marks 由程序查事实：哪些编号是摘要、哪些论文不在库、是不是只看过摘要
class FakeConn:
    def execute(self, sql, params):
        self.ids = params[0]
        return self

    def fetchall(self):
        return [(i, "t") for i in self.ids if i == "2305.06983"]  # 只有 FLARE 在库里


citations = Citations()
citations.add_known(1, Source(None, "2604.26649", "When", "arXiv 摘要", None, "abs", kind="abstract"))
citations.add_known(6, Source(10, "2305.06983", "FLARE", "3.2", None, "text"))
abstract_numbers, missing = context.summary_marks(FakeConn(), summary, citations)
check("找出来源是摘要的编号", abstract_numbers == {1}, abstract_numbers)
check("找出不在库的论文，并知道只看过摘要", missing == {"2604.26649": True}, missing)

# 3. 上一轮引用的原文：返回真正放进来的编号
turn = Turn(4, "q", "a【2】【3】", {"2": {"title": "A", "arxiv_id": "x", "section": "s", "content": "short"},
                                   "3": {"title": "A", "arxiv_id": "x", "section": "s", "content": "word " * 3000}}, 10)
text, shown = context.format_cited(turn)
check("超出上限没放进来的编号不算", shown == {2}, shown)
check("没放进来的编号提示可以用 read_turns 读", "read_turns" in text)

# 4. 联网搜索开关
instructions, tools = setup_for(False)
names = [t["name"] for t in tools]
check("关着：没有 search_arxiv", "search_arxiv" not in names and "search_library" in names, names)
check("关着：指令里提示用户可以打开", "没有打开" in instructions and "search_arxiv 去 arXiv" not in instructions)
instructions, tools = setup_for(True)
check("开着：有 search_arxiv", "search_arxiv" in [t["name"] for t in tools])
check("开着：指令里说明怎么用搜索结果", "卡片" in instructions)
check("同一个开关每次给出的指令和工具完全一样（缓存能命中）", setup_for(True) == setup_for(True))

print(f"\n全部通过（{passed} 项）")
