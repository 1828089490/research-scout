"""checker.py 的纯逻辑测试：不调用模型、不连数据库，几秒钟跑完。

用法：uv run python tests/test_checker.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from checker import check_answer, count_chars, length_limit, rewrite_message, segments  # noqa: E402

passed = 0


def check(name: str, ok: bool, detail="") -> None:
    global passed
    if not ok:
        print(f"✗ {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"✓ {name}")


KNOWN = {1, 2, 3, 4, 5, 6}

# 1. 没问题的回答
r = check_answer("FLARE 在置信度低于阈值时检索【1】。Self-RAG 用反思 token 决定【5】【6】。", KNOWN, KNOWN, None)
check("正常回答没有问题", r.problems == [] and r.warnings == [], r)

# 2. 编造的编号
r = check_answer("阈值是 0.4【9】。", KNOWN, KNOWN, None)
check("编造的编号要重写", len(r.problems) == 1 and "【9】" in r.problems[0], r)

# 3. 格式不对的引用标记（实测出现过）
r = check_answer("……减少不必要的检索开销【1】。【引用：2305.06983 中的相关段落】", KNOWN, KNOWN, None)
check("【引用：……】要重写", len(r.problems) == 1 and "【引用：2305.06983 中的相关段落】" in r.problems[0], r)
check("【1、3】算格式不对", len(check_answer("两者都用阈值【1、3】。", KNOWN, KNOWN, None).problems) == 1)
check("【1】【3】连写不算格式不对", check_answer("两者都用阈值【1】【3】。", KNOWN, KNOWN, None).problems == [])

# 4. 过度引用
r = check_answer("两篇论文都讨论了检索时机【1】【2】【3】【4】。", KNOWN, KNOWN, None)
check("一句话 4 个编号要重写", len(r.problems) == 1 and "4 个编号" in r.problems[0], r)
check("一句话 3 个编号不算多", check_answer("都讨论了检索时机【1】【2】【3】。", KNOWN, KNOWN, None).problems == [])
table = "| 论文 | 触发 | 粒度 | 阈值 |\n| FLARE | 低置信度【1】 | 句子【1】 | θ【2】 | 可调【3】【4】 |"
check("表格一行按单元格算，不算过度引用", check_answer(table, KNOWN, KNOWN, None).problems == [])
check("同一个编号重复出现只算一次", check_answer("见【1】和【1】，还有【1】【2】【3】。", KNOWN, KNOWN, None).problems == [])

# 5. 字数要求的提取
check("不超过 300 字", length_limit(["用户希望以后回答都尽量简短，不超过 300 字。"]) == 300)
check("200字以内", length_limit(["回答控制在200字以内"]) == 200)
check("没有数字的要求不算", length_limit(["以后回答尽量简短"]) is None)
check("后面的要求为准", length_limit(["不超过 300 字", "以后回答不超过 500 字"]) == 500)
check("没有要求", length_limit([]) is None)

# 6. 字数的计算：汉字一个算一个，英文单词、数字各算一个；引用编号、标点不算
check("数字数", count_chars("FLARE 用阈值 θ 判断【1】，θ=0.4。") == 5 + 2, count_chars("FLARE 用阈值 θ 判断【1】，θ=0.4。"))
long_answer = "检索" * 200 + "【1】。"
r = check_answer(long_answer, KNOWN, KNOWN, 300)
check("400 字超过 300 字要重写", len(r.problems) == 1 and "300" in r.problems[0], r)
check("超出 10% 以内不重写", check_answer("检" * 330, KNOWN, KNOWN, 300).problems == [])
check("没有字数要求不检查", check_answer(long_answer, KNOWN, KNOWN, None).problems == [])
check("重写提示允许保留这一轮要求的长度", "以这一轮的要求为准" in r.problems[0])

# 7. 看不到原文的编号：只记警告，不重写
r = check_answer("如第 1 轮的结论【2】。", KNOWN, {1}, None)
check("看不到原文的编号只记警告", r.problems == [] and len(r.warnings) == 1, r)

# 8. 几种问题同时出现，都要列出来
r = check_answer("阈值【9】。【引用：x】", KNOWN, KNOWN, None)
check("多个问题都列出", len(r.problems) == 2, r)
check("重写消息逐条列出问题", rewrite_message(["甲", "乙"]).count("\n- ") == 2)
check("切句", len(segments("一。二！三\n四")) == 4)

print(f"\n全部 {passed} 项通过")
