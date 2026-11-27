"""summarizer.py 里程序负责的部分（校验、渲染、删减）的纯逻辑测试：不调用模型、不连数据库，几秒钟跑完。

用法：uv run python tests/test_summarizer.py
重点是第 5 步新加的 requirements：轮次号要校验、渲染时排在最前、删减时不会被删、旧摘要没有这一项也能用。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from summarizer import SCHEMA, fit_to_budget, merge_papers, render_summary, validate  # noqa: E402

passed = 0


def check(name: str, ok: bool, detail="") -> None:
    global passed
    if not ok:
        print(f"✗ {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"✓ {name}")


def make(requirements=None, conclusions=None) -> dict:
    return {
        "requirements": requirements or [],
        "topics": [{"title": "FLARE 和 Self-RAG 的检索时机对比", "turns": [1, 3]}],
        "papers": [{"arxiv_id": "2305.06983", "title": "Active Retrieval Augmented Generation", "turns": [1]}],
        "conclusions": conclusions or [],
        "open_questions": [],
    }


PAPERS = {"2305.06983": "Active Retrieval Augmented Generation"}
LIMIT = {"text": "以后回答尽量简短，不超过 200 字", "turn": 2}

# 1. 结构：strict 模式要求每个字段都出现在 required 里
check("requirements 是必填字段", "requirements" in SCHEMA["required"])
check("requirements 每项只有 text 和 turn", SCHEMA["properties"]["requirements"]["items"]["required"] == ["text", "turn"])

# 2. 校验：要求的轮次号和别的轮次号一样，不能超出已压缩的范围
check("合法的要求通过校验", validate(make([LIMIT]), {1, 2}, 3, PAPERS) == [])
problems = validate(make([{"text": "只看 2023 年以后的论文", "turn": 9}]), {1, 2}, 3, PAPERS)
check("轮次号超出范围的要求被发现", any("[9]" in p for p in problems), problems)
problems = validate(make([{"text": "回答用英文", "turn": 0}]), {1, 2}, 3, PAPERS)
check("轮次号为 0 的要求被发现", any("[0]" in p for p in problems), problems)

# 3. 渲染：要求排在最前面，带轮次号
text = render_summary(make([LIMIT]), 3)
lines = text.splitlines()
check("要求排在话题前面", lines[1].startswith("用户的要求") and text.index("用户的要求") < text.index("话题："), text)
check("要求带轮次号", "- 以后回答尽量简短，不超过 200 字（第 2 轮）" in lines, text)
check("没有要求时不显示这一节", "用户的要求" not in render_summary(make(), 3))

# 4. 兼容：第 5 步之前存下的摘要没有 requirements 这一项
old = make()
del old["requirements"]
check("旧摘要能渲染", "话题：" in render_summary(old, 3))
check("旧摘要能校验", validate(old, {1, 2}, 3, PAPERS) == [])

# 5. 删减：超过上限时只删最早的结论，要求不能被删
many = [{"text": f"第 {i} 条结论：" + "很长的内容" * 30, "citations": [1], "turn": 1} for i in range(40)]
fitted = fit_to_budget(make([LIMIT], many), 3)
check("超长时删掉了一部分结论", len(fitted["conclusions"]) < len(many), len(fitted["conclusions"]))
check("删减后要求还在", fitted["requirements"] == [LIMIT])

# 6. 论文去重：模型把同一篇论文按章节写成几条时，程序合并成一条，标题用论文标题，轮次号合并
messy = [
    {"arxiv_id": "2310.11511", "title": "Self-RAG · 3.1 Problem Formalization", "turns": [5, 6]},
    {"arxiv_id": "2305.06983", "title": "Active Retrieval Augmented Generation · 3.2.1", "turns": [5]},
    {"arxiv_id": "2310.11511", "title": "Self-RAG · 3.2.1 Training the Critic Model", "turns": [7, 8]},
    {"arxiv_id": "2305.06983", "title": "Active Retrieval Augmented Generation · 3.2 Direct FLARE", "turns": [5]},
]
titles = {"2310.11511": "Self-RAG", "2305.06983": "Active Retrieval Augmented Generation"}
merged = merge_papers(messy, titles)
check("同一篇论文只留一条", [p["arxiv_id"] for p in merged] == ["2310.11511", "2305.06983"], merged)
check("轮次号合并、去重、排序", merged[0]["turns"] == [5, 6, 7, 8] and merged[1]["turns"] == [5], merged)
check("标题换成论文标题", merged[0]["title"] == "Self-RAG", merged)

# 7. 去掉 corrections 以后：结构里没有这一项；以前存的摘要还带着它时，渲染和校验都不受影响
check("结构里没有 corrections", "corrections" not in SCHEMA["properties"] and "corrections" not in SCHEMA["required"])
legacy = make([LIMIT]) | {"corrections": [{"turn": 99, "text": "改写摘要的过程"}]}
check("旧摘要里的 corrections 不再渲染", "更正" not in render_summary(legacy, 3))
check("旧摘要里的 corrections 不参与校验", validate(legacy, {1, 2}, 3, PAPERS) == [])

print(f"\n全部 {passed} 项通过")
