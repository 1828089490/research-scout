"""memory.py 里程序负责的部分（把关、渲染）的纯逻辑测试：不调用模型、不连数据库，几秒钟跑完。

用法：uv run python tests/test_memory.py
第二次请求（模型）判断得对不对，要靠评测用例实测；这里只测：不管模型输出什么，程序都不会写进不该写的东西。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory import (  # noqa: E402
    MAX_CHARS,
    MAX_MEMORIES,
    SCHEMA,
    Memory,
    decision_input,
    is_duplicate,
    plan_update,
    render_profile,
)

passed = 0


def check(name: str, ok: bool, detail="") -> None:
    global passed
    if not ok:
        print(f"✗ {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"✓ {name}")


def decision(action, target=None, content=None, reason="测试") -> dict:
    return {"reason": reason, "action": action, "target": target, "content": content}


TWO = [Memory(11, "用户的研究方向是 RAG 的检索时机"), Memory(12, "用户只看 2023 年以后的论文")]
FULL = [Memory(100 + i, f"用户的第 {i} 条偏好") for i in range(1, MAX_MEMORIES + 1)]

# 1. 结构：strict 模式要求每个字段都在 required 里
check("所有字段都是必填", set(SCHEMA["required"]) == set(SCHEMA["properties"]))

# 2. 四种动作正常执行；编号是展示用的 1–n，程序换回数据库 id
plan = plan_update(TWO, decision("add", content="用户希望回答用简体中文"))
check("add", plan.action == "add" and plan.content == "用户希望回答用简体中文", plan)
plan = plan_update(TWO, decision("replace", 2, "用户只看 2024 年以后的论文"))
check("replace 换回数据库 id", plan.action == "replace" and plan.target_id == 12 and "2024" in plan.content, plan)
plan = plan_update(TWO, decision("delete", 2))
check("delete 换回数据库 id", plan.action == "delete" and plan.target_id == 12, plan)
plan = plan_update(TWO, decision("ignore", reason="只针对这一个问题"))
check("ignore 不写入，并说明原因", plan.action == "none" and "只针对这一个问题" in plan.message, plan)

# 3. 模型输出有问题时不写入
check("编号不存在", plan_update(TWO, decision("delete", 3)).action == "none")
check("编号是 0", plan_update(TWO, decision("replace", 0, "用户……")).action == "none")
check("编号是 null", plan_update(TWO, decision("replace", None, "用户……")).action == "none")
check("内容为空", plan_update(TWO, decision("add", content="  ")).action == "none")
check("内容为 null", plan_update(TWO, decision("add")).action == "none")
check("内容超长", plan_update(TWO, decision("add", content="用" * (MAX_CHARS + 1))).action == "none")
check("内容刚好到上限", plan_update(TWO, decision("add", content="用" * MAX_CHARS)).action == "add")

# 4. 满了：不能新增，替换和删除照常
plan = plan_update(FULL, decision("add", content="用户希望回答用简体中文"))
check("满了不能新增", plan.action == "none" and "已满" in plan.message, plan)
check("满了可以替换", plan_update(FULL, decision("replace", 1, "用户……")).action == "replace")
check("满了可以删除", plan_update(FULL, decision("delete", MAX_MEMORIES)).action == "delete")

# 5. 完全重复：空白和句末标点不同也算重复，不再去问模型
check("完全重复", is_duplicate(TWO, " 用户只看 2023 年以后的论文。"))
check("意思接近但不完全一样，不算重复", not is_duplicate(TWO, "用户只看 2024 年以后的论文"))

# 6. 第二次请求的输入：只取最近 3 条用户消息，每条截到 500 字
said = [f"第 {i} 条消息" for i in range(1, 6)] + ["很长" * 400]
text = decision_input(TWO, said, "用户……")
check("只取最近 3 条用户消息", "第 3 条消息" not in text and "第 4 条消息" in text, text)
check("每条截到 500 字", "很长" * 250 in text and "很长" * 251 not in text)
check("已有记忆带编号", "1. 用户的研究方向" in text and "2. 用户只看" in text)
check("没有记忆时说明", "还没有记忆" in decision_input([], ["你好"], "用户……"))

# 7. C 区的用户档案
check("没有记忆时不放这一段", render_profile([]) is None)
profile = render_profile(TWO)
check("用户档案按顺序编号", "1. 用户的研究方向" in profile and "2. 用户只看" in profile, profile)
check("说明新说法优先", "以新说法为准" in profile)

print(f"\n全部 {passed} 项通过")
