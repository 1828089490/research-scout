"""第 5 步 5c 检索的时间过滤：参数检查、拼出的 SQL 条件、给模型看的说明。不连数据库、不调用模型。

用法：uv run python tests/test_search_filter.py
过滤在数据库里是否真的生效，用 chat.py 实测（见文档专题 2）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from search import year_conditions  # noqa: E402
from tools import SEARCH_LIBRARY, ToolError, check_years, year_range_text  # noqa: E402

passed = 0


def check(name: str, ok: bool, detail="") -> None:
    global passed
    if not ok:
        print(f"✗ {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"✓ {name}")


def refused(year_from, year_to) -> bool:
    try:
        check_years(year_from, year_to)
    except ToolError:
        return True
    return False


# 1. 工具说明：strict 模式要求每个参数都是必填，可选的写成"整数或 null"
props = SEARCH_LIBRARY["parameters"]["properties"]
check("两个年份参数都是必填", {"year_from", "year_to"} <= set(SEARCH_LIBRARY["parameters"]["required"]))
check("年份参数可以是 null", props["year_from"]["type"] == ["integer", "null"] and props["year_to"]["type"] == ["integer", "null"])

# 2. 参数检查
check("只给起始年份", not refused(2023, None))
check("只给结束年份", not refused(None, 2024))
check("都不给", not refused(None, None))
check("起止同一年", not refused(2023, 2023))
check("起始年份大于结束年份要拒绝", refused(2024, 2023))
check("两位数年份要拒绝", refused(23, None))

# 3. 拼出的 SQL 条件：含首尾两年；值放进 params，不拼进 SQL
params: dict = {}
conditions = year_conditions(2023, 2024, params)
check("起始年份用 >= 1 月 1 日", "published_at >= make_date(%(year_from)s, 1, 1)" in conditions[0], conditions)
check("结束年份用 < 下一年 1 月 1 日", "make_date(%(year_to)s + 1, 1, 1)" in conditions[1], conditions)
check("值放进 params", params == {"year_from": 2023, "year_to": 2024}, params)
check("不限定时没有条件", year_conditions(None, None, {}) == [])

# 4. 给模型看的范围说明
check("只有起始年份", year_range_text(2023, None) == "2023 年及以后")
check("只有结束年份", year_range_text(None, 2022) == "2022 年及以前")
check("一段范围", year_range_text(2023, 2024) == "2023–2024 年")
check("同一年", year_range_text(2023, 2023) == "2023 年")

print(f"\n全部 {passed} 项通过")
