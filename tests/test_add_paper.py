"""add_paper：受联网搜索开关控制、每轮上限、编号检查、成没成功按数据库判断、下载失败的处理。不连网、不连数据库。

用法：uv run python tests/test_add_paper.py
真的把论文加进库、模型什么时候决定加，用 chat.py 实测。
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402

import tools  # noqa: E402
from agent import setup_for  # noqa: E402
from tools import ADD_PAPER, ADD_PAPER_MAX_PER_TURN, Citations, ToolContext, execute_tool  # noqa: E402

passed = 0


def check(name: str, ok: bool, detail="") -> None:
    global passed
    if not ok:
        print(f"✗ {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"✓ {name}")


# 换掉真正的入库和数据库查询：library 里"加入成功"的编号记在 library 里
library: dict[str, str] = {"2305.06983": "FLARE"}
calls: list[str] = []


def fake_ingest(conn, client, arxiv_id):
    calls.append(arxiv_id)
    if arxiv_id == "2401.00001":
        raise httpx.ConnectError("down")
    if arxiv_id == "2401.00002":
        return "解析或切块失败"
    if arxiv_id in library:
        return "已在库中，且是最新版本，跳过"
    library[arxiv_id] = f"Paper {arxiv_id}"
    return f"已加入：Paper {arxiv_id}"


tools.ingest_one = fake_ingest
tools.ready_papers = lambda conn, ids: {i: library[i] for i in ids if i in library}


def run(ctx, ids) -> dict:
    return json.loads(execute_tool(ctx, "add_paper", json.dumps({"arxiv_ids": ids})))


# 1. 工具说明和开关
check("参数只有 arxiv_ids，必填", ADD_PAPER["parameters"]["required"] == ["arxiv_ids"])
names_off = [t["name"] for t in setup_for(False)[1]]
names_on = [t["name"] for t in setup_for(True)[1]]
check("关着：工具列表里没有 add_paper", "add_paper" not in names_off and "search_arxiv" not in names_off, names_off)
check("开着：有 add_paper", "add_paper" in names_on)
off_instructions = setup_for(False)[0]
check("关着：指令要求告诉用户必须先打开联网搜索才能加入", "必须先打开联网搜索才能加入" in off_instructions)
check("开着：指令里说明什么时候用 add_paper", "add_paper" in setup_for(True)[0])

r = run(ToolContext(None, None, Citations()), ["2510.22344"])
check("关着时万一调用：交还模型，并说明要告诉用户打开联网搜索", "error" in r and "必须先打开联网搜索" in r["error"] and not calls, r)

# 2. 正常加入
ctx = ToolContext(None, None, Citations(), web_search=True)
r = run(ctx, ["arXiv:2510.22344v2"])
p = r["papers"][0]
check("编号去掉前缀和版本号再加", calls == ["2510.22344"] and p["arxiv_id"] == "2510.22344", calls)
check("成功：按数据库判断在库里，带上标题", p["in_library"] and p["title"] == "Paper 2510.22344", p)
check("成功后提示可以查正文", "search_library" in r["next"])

# 3. 失败的几种情况：其他论文照常处理
calls.clear()
ctx = ToolContext(None, None, Citations(), web_search=True)
r = run(ctx, ["2401.00001", "2401.00002", "not-an-id"])
by_id = {p["arxiv_id"]: p for p in r["papers"]}
check("下载失败：说明原因，不在库里", not by_id["2401.00001"]["in_library"] and "下载失败" in by_id["2401.00001"]["result"], by_id)
check("解析失败：原样带回 library.py 的说明", by_id["2401.00002"]["result"] == "解析或切块失败")
check("编号格式不对：不去下载", "格式不对" in by_id["not-an-id"]["result"] and "not-an-id" not in calls, calls)
check("全部没加上时不提示查正文", "next" not in r)

# 4. 每轮上限：失败的也算处理过
r = run(ctx, ["2401.00003"])
check(f"这一轮已经处理过 {ADD_PAPER_MAX_PER_TURN} 篇：拒绝", "error" in r and "不能再加" in r["error"], r)
ctx = ToolContext(None, None, Citations(), web_search=True)
r = run(ctx, ["2401.00004", "2401.00005", "2401.00006", "2401.00007"])
check("一次给了 4 篇：只加前 3 篇，并说明", len(r["papers"]) == 3 and "2401.00007" in r["over_limit"], r)

# 5. 已在库里的也交给 library.py 处理（它会检查有没有新版本）
ctx = ToolContext(None, None, Citations(), web_search=True)
r = run(ctx, ["2305.06983"])
check("已在库里：照常返回在库里", r["papers"][0]["in_library"] and r["papers"][0]["title"] == "FLARE", r)

check("空列表：交还模型", "error" in run(ToolContext(None, None, Citations(), web_search=True), [" "]))

print(f"\n全部通过（{passed} 项）")
