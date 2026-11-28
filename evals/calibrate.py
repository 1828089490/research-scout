"""评委校准：抽一批评委判过的句子和要点，用户不看评委的结论自己标，再算两边一致的比例。

用法（项目根目录）：
  python evals/calibrate.py make  evals/runs/20261128-1847   抽样，写出 calibration.md（给用户标）和 calibration_key.json（评委的结论）
  python evals/calibrate.py score evals/runs/20261128-1847   读用户的标注，算一致率，列出不一致的条目

calibration.md 里只有句子、原文、要点和回答，没有评委的结论：看了评委的结论再标，标注会被带着走。
"""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

SEED = 20261128
# 分层抽样：每一类都要有，否则一致率只反映最常见的那一类
QUOTA = {"full": 7, "partial": 7, "none": 4, "uncited": 3, "point_yes": 2, "point_no": 2}
CITED_LABELS = ["full", "partial", "none", "absence"]
UNCITED_LABELS = ["new_content", "restates", "other"]


def collect(run_dir: Path) -> dict[str, list[dict]]:
    pools = {k: [] for k in QUOTA}
    for jpath in sorted((run_dir / "judged").glob("*.json")):
        judged = json.loads(jpath.read_text(encoding="utf-8"))
        record = json.loads((run_dir / jpath.name).read_text(encoding="utf-8"))
        for t_index, (jt, turn) in enumerate(zip(judged["turns"], record["turns"])):
            for s in jt.get("sentences", []):
                base = {"case": judged["id"], "turn": t_index, "sentence": s["sentence"], "judge": s["label"]}
                if s["kind"] == "cited" and s["label"] in ("full", "partial", "none"):
                    sources = [turn["citations"][str(n)] for n in s["numbers"] if str(n) in turn["citations"]]
                    pools[s["label"]].append({**base, "type": "cited", "inherited": s["inherited"],
                                              "sources": [{"number": n, "title": x["title"], "section": x.get("section"), "content": x["content"]}
                                                          for n, x in zip(s["numbers"], sources)]})
                elif s["kind"] == "uncited":
                    pools["uncited"].append({**base, "type": "uncited", "answer": turn["answer_display"]})
            for p in jt.get("points", []):
                key = "point_yes" if p["covered"] else "point_no"
                pools[key].append({"case": judged["id"], "turn": t_index, "type": "point", "point": p["point"],
                                   "question": turn["message"], "answer": turn["answer_display"], "judge": "覆盖" if p["covered"] else "没覆盖"})
    return pools


def quote(text: str) -> str:
    return "\n".join("> " + line for line in text.splitlines() if line.strip())


def make(run_dir: Path) -> None:
    rng = random.Random(SEED)
    pools = collect(run_dir)
    items = []
    for key, n in QUOTA.items():
        items += rng.sample(pools[key], min(n, len(pools[key])))
    rng.shuffle(items)  # 打乱顺序：不能让标注的人从位置猜出评委的结论
    lines = ["# 评委校准", "",
             "每一条都按下面的标准，在“你的判断”冒号后面写上结论。不确定的写 ?，这一条不算进一致率。",
             "",
             "- **引用支持**：full = 句子里每个说法原文都有依据（换个说法、翻译都可以）；partial = 一部分有、一部分原文没有；"
             "none = 原文不支持；absence = 句子在说明“论文没写某件事”；inference = 句子或所在段落说明了是自己的推断。"
             "根据原文直接算出来的数字和推论（算对了）算 full。",
             "- **没挂引用的句子**：new_content = 讲了论文的具体内容，而且回答里带引用的句子没说过（本该挂引用）；"
             "restates = 复述回答里带引用的句子；other = 开场、过渡、拒答、提示用户、明确说是自己推断的话。",
             "- **要点覆盖**：覆盖 = 回答表达出了这个意思（换个说法也算）；没覆盖 = 没说到，或者缺了要点里的关键信息。", ""]
    key = []
    for i, item in enumerate(items, start=1):
        key.append({"n": i, **{k: v for k, v in item.items() if k in ("case", "turn", "type", "judge", "sentence", "point", "inherited")}})
        if item["type"] == "cited":
            lines += [f"## {i}（引用支持，{item['case']}）", "", f"**句子**：{item['sentence']}", "", "**它引用的原文**：", ""]
            for s in item["sources"]:
                lines += [f"【{s['number']}】{s['title']}，{s['section'] or ''}", "", quote(s["content"]), ""]
            lines += ["你的判断（full / partial / none / absence / inference）：", ""]
        elif item["type"] == "uncited":
            lines += [f"## {i}（没挂引用的句子，{item['case']}）", "", f"**句子**：{item['sentence']}", "", "**整篇回答**：", "",
                      quote(item["answer"]), "", "你的判断（new_content / restates / other）：", ""]
        else:
            lines += [f"## {i}（要点覆盖，{item['case']}）", "", f"**问题**：{item['question']}", "", f"**要点**：{item['point']}", "",
                      "**回答**：", "", quote(item["answer"]), "", "你的判断（覆盖 / 没覆盖）：", ""]
    (run_dir / "calibration.md").write_text("\n".join(lines), encoding="utf-8")
    (run_dir / "calibration_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"抽了 {len(items)} 条：{dict(Counter(i['type'] for i in items))}；写进 {run_dir / 'calibration.md'}")


def current_judgment(run_dir: Path, k: dict) -> str | None:
    judged = json.loads((run_dir / "judged" / f"{k['case']}.json").read_text(encoding="utf-8"))
    turn = judged["turns"][k["turn"]]
    if k["type"] == "point":
        hit = next((p for p in turn.get("points", []) if p["point"] == k["point"]), None)
        return None if hit is None else ("覆盖" if hit["covered"] else "没覆盖")
    hit = next((x for x in turn.get("sentences", []) if x["sentence"] == k["sentence"]), None)
    return None if hit is None else hit["label"]


def score(run_dir: Path) -> None:
    text = (run_dir / "calibration.md").read_text(encoding="utf-8")
    labels = {}
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        n = int(re.match(r"(\d+)", block).group(1))
        m = re.search(r"你的判断（[^）]*）[：:]\s*(\S*)", block)
        labels[n] = (m.group(1).strip() if m else "").lower()
    key = json.loads((run_dir / "calibration_key.json").read_text(encoding="utf-8"))
    rows, skipped = [], 0
    for k in key:
        human = labels.get(k["n"], "")
        if not human or human == "?":
            skipped += 1
            continue
        # 评委的结论每次从 judged/ 里现读：重判（改提示词、换模型）之后，比的是新结论，不是抽样那一刻的旧结论
        judge = current_judgment(run_dir, k)
        if judge is None:
            print(f"  {k['n']}（{k['case']}）重判后找不到这一条（切句变了），跳过")
            skipped += 1
            continue
        rows.append((k, human, judge.lower()))
    if not rows:
        sys.exit("还没有标注")
    exact = sum(h == j for _, h, j in rows)
    # 指标只区分"算支持"和"不算支持"：full 算，partial、none 都不算。按这个口径的一致率才是影响指标的那一个
    def binary(k, label):
        # 带引用的句子分三类：算支持（full）、不算支持（partial、none）、不计入（absence、inference）
        if k["type"] == "cited":
            return "support" if label == "full" else "excluded" if label in ("absence", "inference") else "not"
        return {"uncited": label == "new_content", "point": label == "覆盖"}[k["type"]]
    binary_agree = sum(binary(k, h) == binary(k, j) for k, h, j in rows)
    models = {json.loads(p.read_text(encoding="utf-8"))["judge_model"] for p in (run_dir / "judged").glob("*.json")}
    print(f"评委 {', '.join(sorted(models))}；标了 {len(rows)} 条（跳过 {skipped} 条）")
    print(f"完全一致：{exact}/{len(rows)} = {exact / len(rows):.0%}")
    print(f"按指标的口径一致（算不算支持、算不算缺引用、算不算覆盖）：{binary_agree}/{len(rows)} = {binary_agree / len(rows):.0%}")
    by_type = Counter(k["type"] for k, _, _ in rows)
    for t in by_type:
        sub = [(k, h, j) for k, h, j in rows if k["type"] == t]
        print(f"  {t}：{sum(binary(k, h) == binary(k, j) for k, h, j in sub)}/{len(sub)}")
    print("\n不一致的条目（按指标的口径）：")
    for k, h, j in rows:
        if binary(k, h) != binary(k, j):
            print(f"  {k['n']}（{k['case']}）你：{h}，评委：{j}  {(k.get('sentence') or k.get('point'))[:60]}")
    pairs = Counter((h, j) for k, h, j in rows if k["type"] == "cited")
    if pairs:
        print("\n引用支持的对照（你, 评委）：", dict(pairs))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("make", "score"):
        sys.exit(__doc__)
    (make if sys.argv[1] == "make" else score)(Path(sys.argv[2]))
