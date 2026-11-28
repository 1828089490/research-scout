"""配对比较两次运行：同一批用例，逐条看过没过有没有翻转，再比各项指标。只读本地文件，不调用模型。

用法（项目根目录）：
  python evals/compare.py evals/runs/<改动前> evals/runs/<改动后>

只比两次都跑过的用例。比两个总数会把"题目难易"的波动混进来；逐条看翻转，只有结果不同的用例才有信息量。
翻转的显著性用符号检验：假设改动没有效果，每条翻转的方向像抛硬币，算出"至少这么偏"的概率。
"""

import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import NEEDS_CITATION, case_reasons, load, task_done, turn_verdicts  # noqa: E402


def sign_test(fixed: int, broken: int) -> float:
    """双侧符号检验的 p 值"""
    n = fixed + broken
    if n == 0:
        return 1.0
    k = max(fixed, broken)
    tail = sum(comb(n, i) for i in range(k, n + 1)) / 2**n
    return min(1.0, 2 * tail)


def stats(pairs: list[tuple[dict, dict]]) -> dict:
    points = [p for _, j in pairs for jt in j["turns"] for p in jt.get("points", [])]
    sentences = [s for _, j in pairs for jt in j["turns"] for s in jt.get("sentences", [])]
    needing = [s for s in sentences if (s["kind"] == "cited" and s["label"] in NEEDS_CITATION) or (s["kind"] == "uncited" and s["label"] == "new_content")]
    turns = [t for r, _ in pairs for t in r["turns"] if "steps" in t]
    return {
        "要点覆盖": (sum(p["covered"] for p in points), len(points)),
        "引用支持": (sum(1 for s in needing if s["kind"] == "cited" and s["label"] == "full"), len(needing)),
        "partial 句数": sum(1 for s in sentences if s.get("label") == "partial"),
        "inference 句数": sum(1 for s in sentences if s.get("label") == "inference"),
        "平均步数": sum(t["steps"] for t in turns) / len(turns),
        "中位耗时": sorted(t["seconds"] for t in turns)[len(turns) // 2],
        "Agent 花费": sum(r["usage"]["usd"] for r, _ in pairs),
    }


def main(before_dir: Path, after_dir: Path) -> None:
    before = {r["id"]: (r, j) for r, j in load(before_dir)}
    after = {r["id"]: (r, j) for r, j in load(after_dir)}
    common = sorted(set(before) & set(after))
    print(f"改动前 {before_dir.name}，改动后 {after_dir.name}；两次都跑过的用例 {len(common)} 条\n")

    for label, judge in (("用例通过", lambda r, j: not case_reasons(r, j)),
                         ("任务完成", lambda r, j: task_done(r, j) if r["type"] in ("single", "A") else None)):
        rows = [(cid, judge(*before[cid]), judge(*after[cid])) for cid in common]
        rows = [x for x in rows if x[1] is not None]
        fixed = [cid for cid, b, a in rows if not b and a]
        broken = [cid for cid, b, a in rows if b and not a]
        print(f"{label}：{sum(b for _, b, _ in rows)}/{len(rows)} → {sum(a for _, _, a in rows)}/{len(rows)}")
        print(f"  修好 {len(fixed)} 条：{', '.join(fixed) or '无'}")
        print(f"  改坏 {len(broken)} 条：{', '.join(broken) or '无'}")
        print(f"  符号检验 p = {sign_test(len(fixed), len(broken)):.2f}\n")

    sb = stats([before[c] for c in common])
    sa = stats([after[c] for c in common])
    print("指标（只算这批用例）：")
    for key in sb:
        b, a = sb[key], sa[key]
        if isinstance(b, tuple):
            print(f"  {key}：{b[0]}/{b[1]} = {b[0] / b[1]:.0%} → {a[0]}/{a[1]} = {a[0] / a[1]:.0%}")
        elif isinstance(b, float):
            print(f"  {key}：{b:.2f} → {a:.2f}")
        else:
            print(f"  {key}：{b} → {a}")

    print("\n逐条变化（只列有变化的）：")
    for cid in common:
        rb, ra = case_reasons(*before[cid]), case_reasons(*after[cid])
        if rb == ra:
            continue
        gone = [x for x in rb if x not in ra]
        new = [x for x in ra if x not in rb]
        if not gone and not new:
            continue
        print(f"- {cid}：{'过' if not rb else '没过'} → {'过' if not ra else '没过'}")
        for x in gone:
            print(f"    − {x[:110]}")
        for x in new:
            print(f"    + {x[:110]}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
