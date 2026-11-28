"""评测环境的论文库：核对清单 → 选新论文 → 入库。清单在 evals/library_papers.json。

用法（在项目根目录）：
  uv run python evals/build_library.py check         只核对：去 arXiv 查每个编号的标题，和清单对一遍。不写数据库、不改文件
  uv run python evals/build_library.py pick-recent   按 recent_queries 去 arXiv 搜 recent_since 以后的新论文，写进清单的 recent（只改清单文件）
  uv run python evals/build_library.py ingest        把清单里的论文全部入库（已在库里的跳过），流程和 library.py 一样

check 和 pick-recent 只访问 arXiv，不调用 OpenAI；ingest 要调用 OpenAI 算向量（约 6 美分），并写入 DATABASE_URL 指向的数据库。
"""

import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arxiv_client import ARXIV_API_URL, NS, _get, build_search_query, parse_entry  # noqa: E402

LIST_FILE = Path(__file__).resolve().parent / "library_papers.json"
BATCH = 40  # 一次请求查多少个编号（id_list），一次请求比一篇一篇查快得多
TITLE_SIMILARITY = 0.85  # 标题相似度低于这个就算对不上（大小写、标点、副标题的细微差别不算错）


def load() -> dict:
    return json.loads(LIST_FILE.read_text(encoding="utf-8"))


def save(data: dict) -> None:
    LIST_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def all_papers(data: dict) -> list[dict]:
    return data["existing"] + data["classic"] + data["recent"]


def normalize(title: str) -> str:
    return re.sub(r"[^0-9a-z]+", " ", title.lower()).strip()


def same_title(expected: str, actual: str) -> bool:
    a, b = normalize(expected), normalize(actual)
    return a == b or a.startswith(b) or b.startswith(a) or SequenceMatcher(None, a, b).ratio() >= TITLE_SIMILARITY


def fetch_metadata(arxiv_ids: list[str]) -> dict[str, dict]:
    # arXiv 接口的 id_list：一次请求查一批编号。查不到的编号不会出现在结果里
    found = {}
    for start in range(0, len(arxiv_ids), BATCH):
        batch = arxiv_ids[start : start + BATCH]
        response = _get(ARXIV_API_URL, params={"id_list": ",".join(batch), "max_results": len(batch)})
        response.raise_for_status()
        for entry in ET.fromstring(response.content).findall("atom:entry", NS):
            # 编号不存在时，arXiv 可能返回一条"错误"条目，它的 id 不是 .../abs/编号 的形式
            if "/abs/" not in (entry.findtext("atom:id", namespaces=NS) or ""):
                continue
            paper = parse_entry(entry)
            found[paper["arxiv_id"]] = paper
    return found


def check(data: dict) -> None:
    papers = all_papers(data)
    found = fetch_metadata([p["arxiv_id"] for p in papers])
    bad = 0
    for p in papers:
        actual = found.get(p["arxiv_id"])
        if actual is None:
            bad += 1
            print(f"✗ {p['arxiv_id']}  arXiv 上查不到。清单上写的是：{p['title']}")
        elif not same_title(p["title"], actual["title"]):
            bad += 1
            print(f"✗ {p['arxiv_id']}  标题对不上\n    清单：{p['title']}\n    arXiv：{actual['title']}")
    print(f"\n共 {len(papers)} 篇，对上 {len(papers) - bad} 篇，有问题 {bad} 篇")


def pick_recent(data: dict) -> None:
    # 只要 recent_since 以后提交的论文：被测模型训练时没见过，测得出是不是真的靠检索在回答
    since = data["recent_since"].replace("-", "")
    # recent_exclude：人工看过、觉得不合适的（比如不属于人工智能方向），重选时跳过
    taken = {p["arxiv_id"] for p in data["existing"] + data["classic"]} | set(data.get("recent_exclude", []))
    recent = []
    for q in data["recent_queries"]:
        query = f"{build_search_query(q['keywords'])} AND submittedDate:[{since}0000 TO 210012312359]"
        response = _get(ARXIV_API_URL, params={"search_query": query, "max_results": 30})
        response.raise_for_status()
        picked = 0
        for entry in ET.fromstring(response.content).findall("atom:entry", NS):
            paper = parse_entry(entry)
            if paper["arxiv_id"] in taken:
                continue
            taken.add(paper["arxiv_id"])
            recent.append({"arxiv_id": paper["arxiv_id"], "title": paper["title"], "topic": q["topic"]})
            print(f"  {q['topic']:<12} {paper['arxiv_id']}  {paper['published_at']:%Y-%m-%d}  {paper['title']}")
            picked += 1
            if picked == q["count"]:
                break
        if picked < q["count"]:
            print(f"  （{q['keywords']}：只找到 {picked} 篇，少于 {q['count']} 篇）")
    data["recent"] = recent
    save(data)
    print(f"\n已写进清单的 recent：{len(recent)} 篇。请看一眼标题是否都是人工智能方向，不合适的告诉我")


def ingest(data: dict) -> None:
    import psycopg
    from dotenv import load_dotenv
    from openai import AuthenticationError, OpenAI

    from library import add_paper

    load_dotenv()
    papers = all_papers(data)
    client = OpenAI()
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        ready = {row[0] for row in conn.execute("SELECT arxiv_id FROM papers WHERE ingest_status = 'ready'").fetchall()}
        todo = [p for p in papers if p["arxiv_id"] not in ready]
        print(f"清单 {len(papers)} 篇，已在库里 {len(papers) - len(todo)} 篇，这次要加 {len(todo)} 篇")
        failed = []
        for i, p in enumerate(todo, start=1):
            try:
                message = add_paper(conn, client, p["arxiv_id"])
            except AuthenticationError:
                raise  # 密钥不对时，后面每一篇都会失败，直接停下
            except Exception as e:
                # 一篇出错不影响其他篇；重跑时已经入库的会跳过，接着做剩下的
                message = f"失败（{type(e).__name__}: {e}）"
            print(f"[{i}/{len(todo)}] {p['arxiv_id']}：{message}")
            # 成没成功按数据库判断，不按返回的文字："解析或切块失败"这类情况 add_paper 是返回一句话，不抛异常
            status = conn.execute("SELECT ingest_status FROM papers WHERE arxiv_id = %s", (p["arxiv_id"],)).fetchone()
            if status is None or status[0] != "ready":
                failed.append(p["arxiv_id"])
        count = conn.execute("SELECT count(*) FROM papers WHERE ingest_status = 'ready'").fetchone()[0]
    print(f"\n论文库现在共 {count} 篇（ready）。" + (f"失败 {len(failed)} 篇，重新运行即可继续：{' '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    commands = {"check": check, "pick-recent": pick_recent, "ingest": ingest}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](load())
