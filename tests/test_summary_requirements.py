"""摘要里的 requirements 必须是用户自己说的：程序按"两字片段"的重合比例检查。不调用模型、不连数据库。

用法：uv run python tests/test_summary_requirements.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from summarizer import REQUIREMENT_MIN_COVERAGE, coverage, drop_unsourced_requirements  # noqa: E402

passed = 0


def check(name: str, ok: bool, detail="") -> None:
    global passed
    if not ok:
        print(f"✗ {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"✓ {name}")


# 实测里出过的错：第 1 轮助手的建议被记成了用户的要求（data/web_search_test.txt）
question = "有没有 2024 年以后讲 RAG 什么时候触发检索的论文？"
assistant_offer = "在 arXiv（库外）查找 2024 年及以后是否有专门研究“何时触发检索”的论文；或者在这篇 2412.15246 里把相关整节读出来（我可以用 read_section），以确认是否有更明确的讨论。"
check("助手的建议：重合比例低于门槛", coverage(assistant_offer, question) < REQUIREMENT_MIN_COVERAGE, coverage(assistant_offer, question))
check("用户原话：通过", coverage("只看 2023 年以后的论文", "接下来只看 2023 年以后的论文，FLARE 怎么样？") >= REQUIREMENT_MIN_COVERAGE)
check("略改写：通过", coverage("回答不超过 200 字", "以后的回答都控制在200字以内吧") >= REQUIREMENT_MIN_COVERAGE)
check("改写较多：通过", coverage("回答用表格", "后面的对比都给我列成表格") >= REQUIREMENT_MIN_COVERAGE)
check("英文：通过", coverage("answer in English", "please answer in English from now on") >= REQUIREMENT_MIN_COVERAGE)
check("空文本不报错", coverage("", "x") == 0.0)

summary = {
    "requirements": [
        {"text": assistant_offer, "turn": 1},
        {"text": "只看 2023 年以后的论文", "turn": 2},
        {"text": "回答简短一点", "turn": 0},  # 旧摘要里的要求：那一轮不在这一批里，不检查
    ]
}
dropped = drop_unsourced_requirements(summary, {1: question, 2: "以后只看 2023 年以后的论文"})
check("去掉助手的建议", dropped == [{"text": assistant_offer, "turn": 1}], dropped)
check("留下用户说的和旧摘要里的", [r["turn"] for r in summary["requirements"]] == [2, 0], summary["requirements"])
check("以前存的摘要没有 requirements 也不报错", drop_unsourced_requirements({}, {1: "q"}) == [])

print(f"\n全部通过（{passed} 项）")
