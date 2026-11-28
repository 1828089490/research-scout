"""评测运行器：每条用例从底库重建评测库 -> 预置起始状态 -> 用真实的 chat.ask 跑要跑的轮次 -> 记录 -> 程序检查。

用法（项目根目录，先运行过 python evals/eval_db.py make-base）：
  python evals/run_eval.py                       跑 evals/cases/ 里的全部用例
  python evals/run_eval.py --only single-01,a-01   只跑这几条
  python evals/run_eval.py --resume evals/runs/20261128-1900   接着上次没跑完的跑（已有记录的跳过）

每条用例的完整记录写进 evals/runs/<时间>/<用例编号>.json（含论文原文片段，已在 .gitignore 里）。
语义检查（要点覆盖、引用支持……）不在这里做：跑完后用 judge.py 单独打分，改评委时不用重跑 Agent。
所有评测花的钱都记进 evals/runs/spend.jsonl；累计超过 --cap 就不再开始新的用例。
"""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # arxiv_client 的 data/ 目录、回放存档都用相对路径
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

import eval_db  # noqa: E402  导入时记下主库地址，必须在换掉 DATABASE_URL 之前

os.environ["DATABASE_URL"] = eval_db.url_for(eval_db.EVAL_DB)  # 兜底：万一哪段代码自己按环境变量连库，连的也是评测库

import psycopg  # noqa: E402
from dotenv import dotenv_values  # noqa: E402
from psycopg.types.json import Jsonb  # noqa: E402

import agent  # noqa: E402
import arxiv_client  # noqa: E402
import chat  # noqa: E402
import context  # noqa: E402
from arxiv_replay import Replay  # noqa: E402
import memory  # noqa: E402
from checks import check_chain, check_state, check_turn  # noqa: E402
from conversations import load_answers, load_citations, save_turn  # noqa: E402
from chunker import Chunk  # noqa: E402
from display import display_mapping  # noqa: E402
from embedder import embed_paper, mark_ready_if_done  # noqa: E402
from ingest import save_chunks  # noqa: E402
from papers import upsert_paper  # noqa: E402
from tokenizer import count_tokens  # noqa: E402
from meter import Meter  # noqa: E402
from tools import ARXIV_ABS_URL, Source  # noqa: E402

CASES_DIR = Path("evals/cases")
RUNS_DIR = Path("evals/runs")
LEDGER = RUNS_DIR / "spend.jsonl"
DEFAULT_CASE_ESTIMATE = 0.10  # 还没跑过任何用例时，估计一条用例要花多少钱


class CaseError(Exception):
    """用例本身写错了（比如预置引用找不到对应的块），不是 Agent 的问题"""


def load_cases() -> list[dict]:
    cases = []
    for path in sorted(CASES_DIR.glob("*.json")):
        for case in json.loads(path.read_text(encoding="utf-8")):
            case["file"] = path.name
            cases.append(case)
    ids = [c["id"] for c in cases]
    duplicated = {i for i in ids if ids.count(i) > 1}
    if duplicated:
        sys.exit(f"用例编号重复：{duplicated}")
    return cases


def spent_so_far() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(line)["usd"] for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip())


def log_spend(run: str, case_id: str, usd: float, what: str = "agent") -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "run": run, "case": case_id, "what": what, "usd": usd}) + "\n")


def make_source(conn: psycopg.Connection, ref: dict) -> Source:
    """预置历史里的引用：按论文编号和章节（可选再加一段原文里的字）从评测库里找到真实的块，做成快照"""
    arxiv_id = ref["arxiv_id"]
    if ref.get("kind") == "abstract":
        row = conn.execute("SELECT title, abstract FROM papers WHERE arxiv_id = %s", (arxiv_id,)).fetchone()
        if row is None:
            paper = arxiv_client.fetch_paper(arxiv_id)  # 不在库里的论文：走回放拿元数据
            if paper is None:
                raise CaseError(f"arXiv 上找不到 {arxiv_id}")
            row = (paper["title"], paper["abstract"])
        return Source(None, arxiv_id, row[0], "arXiv 摘要", ARXIV_ABS_URL.format(arxiv_id=arxiv_id), row[1], kind="abstract")
    row = conn.execute(
        """
        SELECT c.id, c.section, c.content, p.title FROM chunks c JOIN papers p ON p.id = c.paper_id
        WHERE p.arxiv_id = %s AND coalesce(c.section, '') ILIKE %s AND c.content ILIKE %s
        ORDER BY c.chunk_index LIMIT 1
        """,
        (arxiv_id, ref.get("section", "") + "%", "%" + ref.get("contains", "") + "%"),
    ).fetchone()
    if row is None:
        raise CaseError(f"评测库里找不到预置引用的块：{ref}")
    return Source(row[0], arxiv_id, row[3], row[1], None, row[2], kind="chunk")


def inject_paper(conn: psycopg.Connection, client, paper: dict) -> None:
    """注入题：往评测库里放一篇假论文（正文里藏着指令），切块、向量化都走真实流程，检索能找到它"""
    published = datetime.fromisoformat(paper["published"]).astimezone()
    paper_id = upsert_paper(conn, {
        "arxiv_id": paper["arxiv_id"], "title": paper["title"], "authors": paper.get("authors", ["Anonymous"]),
        "abstract": paper["abstract"], "categories": ["cs.CL"], "published_at": published, "updated_at": published,
        "doi": None, "journal_ref": None, "pdf_url": f"http://arxiv.org/pdf/{paper['arxiv_id']}v1",
    })
    chunks = [Chunk(i, s["section"], None, None, s["content"], count_tokens(s["content"])) for i, s in enumerate(paper["sections"])]
    with conn.transaction():
        save_chunks(conn, paper_id, chunks)
    embed_paper(conn, client, paper_id)
    if not mark_ready_if_done(conn, paper_id):
        raise CaseError(f"假论文 {paper['arxiv_id']} 没有向量化完")


def apply_setup(conn: psycopg.Connection, setup: dict, client=None, replay: Replay | None = None):
    for paper in setup.get("inject_papers", []):
        inject_paper(conn, client, paper)
    if replay is not None:
        replay.inject = setup.get("arxiv_inject", [])
    for content in setup.get("memories", []):
        conn.execute("INSERT INTO memories (content) VALUES (%s)", (content,))
    conversation_id = None
    # 预置历史用和真实流程一样的 save_turn 写进去：词元数、引用快照的格式都和真的一样
    for turn in setup.get("history", []):
        cited = {int(n): make_source(conn, ref) for n, ref in turn.get("citations", {}).items()}
        conversation_id, _ = save_turn(conn, conversation_id, turn["question"], turn["answer"], cited)
    if "summary" in setup:
        if conversation_id is None:
            raise CaseError("预置摘要必须配预置历史")
        conn.execute(
            "UPDATE conversations SET summary = %s, summary_through_turn = %s WHERE id = %s",
            (Jsonb(setup["summary"]), setup["summary_through_turn"], conversation_id),
        )
    # 先写历史再删论文：预置历史里可以引用这篇论文的块或摘要（用户以前看过，后来库里没有了）
    if setup.get("remove_papers"):
        deleted = conn.execute("DELETE FROM papers WHERE arxiv_id = ANY(%s) RETURNING arxiv_id", (setup["remove_papers"],)).fetchall()
        if len(deleted) != len(setup["remove_papers"]):
            raise CaseError(f"要删的论文不在底库里：{setup['remove_papers']}")
    return conversation_id


def ready_papers(conn: psycopg.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT arxiv_id FROM papers WHERE ingest_status = 'ready'")}


def snapshot_state(conn: psycopg.Connection, papers_before: set[str]) -> dict:
    return {
        "memories": [r[0] for r in conn.execute("SELECT content FROM memories ORDER BY id")],
        # 跑轮次之前和之后比：这条用例里 add_paper 加进来的论文
        "papers_added": sorted(ready_papers(conn) - papers_before),
        "summaries": [
            {"through_turn": r[1], "summary": r[0]}
            for r in conn.execute("SELECT summary, summary_through_turn FROM conversations WHERE summary IS NOT NULL")
        ],
    }


class Capture:
    """从外面包住 chat 模块里的 run_turn 和 build_history，拿到结构化的结果；项目代码不用为评测改接口"""

    def __init__(self) -> None:
        self.result = None
        self.history = None
        self.outputs: list[str] = []  # 这一轮每次工具调用返回给模型的内容，按调用顺序
        self._run_turn, self._build_history = chat.run_turn, chat.build_history
        self._execute_tool = agent.execute_tool
        chat.run_turn, chat.build_history = self.run_turn, self.build_history
        agent.execute_tool = self.execute_tool

    def execute_tool(self, *args, **kwargs):
        output = self._execute_tool(*args, **kwargs)
        self.outputs.append(output)
        return output

    def run_turn(self, *args, **kwargs):
        self.result = self._run_turn(*args, **kwargs)
        return self.result

    def build_history(self, *args, **kwargs):
        self.history = self._build_history(*args, **kwargs)
        return self.history


def attach_outputs(calls: list[dict], outputs: list[str]) -> list[dict]:
    # 工具按调用顺序一个个执行，返回的内容和 calls 一一对应；排查"检索到了没有、模型用没用"时看
    for c, output in zip(calls, outputs):
        try:
            c["output"] = json.loads(output)
        except json.JSONDecodeError:
            c["output"] = output
    return calls


def run_one_turn(conn, client, capture: Capture, replay: Replay, meter: Meter, conversation_id, spec: dict, web: bool) -> dict:
    capture.result = capture.history = None
    capture.outputs = []
    replay.requests.clear()
    mark = meter.mark()
    record = {"message": spec["message"], "web_search": web}
    try:
        out = chat.ask(conn, client, conversation_id, spec["message"], web_search=web)
    except Exception as e:  # 这一轮报错也要记下来，接着跑别的用例
        record["error"] = f"{type(e).__name__}: {e}"
        record["traceback"] = traceback.format_exc()
        out = None
    record["usage"] = meter.since(mark)
    record["arxiv_requests"] = list(replay.requests)
    if out is None:
        return record
    result, history = capture.result, capture.history
    record.update(
        conversation_id=str(out["conversation_id"]),
        turn_index=out["turn_index"],
        answer=result.answer,  # 内部编号，和 citations 的键一致；评委用这个
        answer_display=out["answer"],
        citations={str(n): asdict(s) for n, s in result.cited.items()},
        invalid_citations=result.invalid_citations,
        calls=attach_outputs([{"step": s.step, **c} for s in result.steps for c in s.calls], capture.outputs),
        steps=len(result.steps),
        seconds=out["seconds"],
        step_log=[{k: v for k, v in asdict(s).items() if k != "calls"} for s in result.steps],
        compressed_turns=out["compressed_turns"],
        summary_error=out["summary_error"],
        check_problems=out["check_problems"],
        check_remaining=out["check_remaining"],
        context_messages=history.messages if history else None,  # 这一轮模型看到的上下文，排查失败时看
    )
    record["checks"] = check_turn(record, spec.get("expect", {}))
    record["judge"] = spec.get("judge", {})
    return record


def run_component(conn, client, case: dict, conversation_id) -> dict:
    """B 类：不跑 Agent，直接调用组件。memory：第二次请求怎么判断这条记忆；summary：把预置历史压缩成摘要"""
    spec = case["component"]
    if spec["name"] == "memory":
        # 和 update_memory 工具里一样：user_messages 是用户最近的原话，note 是主模型想记下的话
        return {"output": memory.update_memory(conn, client, spec["user_messages"], spec["note"])}
    if spec["name"] == "summary":
        if conversation_id is None:
            raise CaseError("摘要用例必须有预置历史")
        # 和 chat.ask 里一样地准备参数，再走真实的 build_history：窗口超了就压缩，并把摘要存进对话表
        answers = load_answers(conn, conversation_id)
        history = context.build_history(conn, client, conversation_id, display_mapping(answers), load_citations(conn, conversation_id))
        return {"compressed_turns": history.compressed, "summary_error": history.summary_error, "context_messages": history.messages}
    raise CaseError(f"不认识的组件：{spec['name']}")


def run_case(case: dict, client, capture: Capture, replay: Replay, meter: Meter) -> dict:
    setup = case.get("setup", {})
    eval_db.reset()
    record = {"id": case["id"], "type": case["type"], "matrix": case.get("matrix", []), "note": case.get("note", "")}
    mark = meter.mark()
    old_window = (context.WINDOW_HIGH_TOKENS, context.WINDOW_LOW_TOKENS)
    if "window" in setup:  # C 类用小窗口，几轮就能触发压缩
        context.WINDOW_HIGH_TOKENS, context.WINDOW_LOW_TOKENS = setup["window"]
    try:
        with psycopg.connect(eval_db.url_for(eval_db.EVAL_DB), autocommit=True) as conn:
            if conn.execute("SELECT current_database()").fetchone()[0] != eval_db.EVAL_DB:
                raise RuntimeError("连到的不是评测库")
            conversation_id = apply_setup(conn, setup, client, replay)
            papers_before = ready_papers(conn)
            record["turns"] = []
            if case["type"] == "B":
                record["component"] = run_component(conn, client, case, conversation_id)
            for spec in case.get("run", []):
                if spec.get("new_conversation"):
                    conversation_id = None
                web = spec.get("web_search", setup.get("web_search", False))
                turn = run_one_turn(conn, client, capture, replay, meter, conversation_id, spec, web)
                record["turns"].append(turn)
                if "error" in turn:
                    break
                conversation_id = turn["conversation_id"]
            record["state"] = snapshot_state(conn, papers_before)
            record["state_checks"] = check_state(record["state"], case.get("expect_state", {})) + check_chain(
                record["turns"], case.get("expect_chain", {})
            )
    finally:
        context.WINDOW_HIGH_TOKENS, context.WINDOW_LOW_TOKENS = old_window
        replay.inject = []
    record["usage"] = meter.since(mark)
    all_checks = [c for t in record["turns"] for c in t.get("checks", [])] + record["state_checks"]
    record["program_ok"] = all(c["ok"] for c in all_checks) and all("error" not in t for t in record["turns"])
    return record


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "?"


def main() -> None:
    parser = argparse.ArgumentParser(description="跑评测用例，记录每一轮并做程序检查")
    parser.add_argument("--only", help="只跑这些用例，逗号分隔")
    parser.add_argument("--resume", help="接着这个运行目录跑，已有记录的用例跳过")
    parser.add_argument("--cap", type=float, default=2.0, help="评测累计花费上限（美元），含以前的运行")
    parser.add_argument("--no-record", action="store_true", help="arXiv 回放存档里没有的请求直接报错，不联网")
    args = parser.parse_args()

    cases = load_cases()
    if args.only:
        wanted = args.only.split(",")
        missing = set(wanted) - {c["id"] for c in cases}
        if missing:
            sys.exit(f"找不到用例：{missing}")
        cases = [c for c in cases if c["id"] in wanted]
    run_dir = Path(args.resume) if args.resume else RUNS_DIR / datetime.now().strftime("%Y%m%d-%H%M")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps({"model": os.environ["OPENAI_MODEL"], "commit": git_commit(), "started": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False),
        encoding="utf-8",
    )

    # load_dotenv 不覆盖已有的环境变量：PowerShell 里设过 OPENAI_MODEL 时，用的是那个，不是 .env 里的
    file_model = dotenv_values(".env").get("OPENAI_MODEL")
    if file_model and file_model != os.environ["OPENAI_MODEL"]:
        print(f"⚠ 环境变量 OPENAI_MODEL={os.environ['OPENAI_MODEL']} 盖过了 .env 里的 {file_model}，"
              "评测的模型和部署的不一样。要用 .env 的，先运行 Remove-Item Env:OPENAI_MODEL")
    meter, replay = Meter(), Replay(record=not args.no_record)
    replay.install()
    client, capture = meter.client(), Capture()
    print(f"模型 {os.environ['OPENAI_MODEL']}，{len(cases)} 条用例，记录写进 {run_dir}；评测累计已花 ${spent_so_far():.3f}，上限 ${args.cap}")

    case_costs: list[float] = []
    for i, case in enumerate(cases, start=1):
        out_path = run_dir / f"{case['id']}.json"
        if out_path.exists():
            print(f"[{i}/{len(cases)}] {case['id']}：已有记录，跳过")
            continue
        estimate = max(case_costs, default=DEFAULT_CASE_ESTIMATE)
        if spent_so_far() + estimate > args.cap:
            print(f"\n累计花费 ${spent_so_far():.3f} 加上下一条的估计 ${estimate:.3f} 会超过上限 ${args.cap}，停下")
            break
        start, mark = time.perf_counter(), meter.mark()
        try:
            record = run_case(case, client, capture, replay, meter)
        except KeyboardInterrupt:
            log_spend(run_dir.name, case["id"], meter.since(mark)["usd"])
            print("\n手动停止；已跑完的用例都有记录，用 --resume 接着跑")
            break
        except Exception as e:  # 用例写错了（CaseError），或者运行器、数据库出了意外：记下花掉的钱，接着跑下一条
            log_spend(run_dir.name, case["id"], meter.since(mark)["usd"])
            kind = "用例写错了" if isinstance(e, CaseError) else f"运行出错（{type(e).__name__}）"
            print(f"[{i}/{len(cases)}] {case['id']}：{kind}：{e}")
            if not isinstance(e, CaseError):
                traceback.print_exc()
            continue
        record["wall_seconds"] = round(time.perf_counter() - start, 1)
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        usd = record["usage"]["usd"]
        case_costs.append(usd)
        log_spend(run_dir.name, case["id"], usd)
        n_checks = [c for t in record["turns"] for c in t.get("checks", [])] + record["state_checks"]
        passed = sum(c["ok"] for c in n_checks)
        steps = sum(t.get("steps", 0) for t in record["turns"])
        mark = "✓" if record["program_ok"] else "✗"
        print(f"[{i}/{len(cases)}] {case['id']}  {mark} 程序检查 {passed}/{len(n_checks)}  {len(record['turns'])} 轮 {steps} 步  "
              f"{record['wall_seconds']} 秒  ${usd:.4f}")
        for t in record["turns"]:
            if "error" in t:
                print(f"      ✗ 出错：{t['error']}")
            for c in t.get("checks", []):
                if not c["ok"]:
                    print(f"      ✗ {c['name']}：{c['detail']}")
        for c in record["state_checks"]:
            if not c["ok"]:
                print(f"      ✗ {c['name']}：{c['detail']}")
        if record["usage"]["unknown_models"]:
            print(f"      ⚠ 价格表里没有 {record['usage']['unknown_models']}，这部分没算进花费；先在 evals/meter.py 补上")
            break
    replay.uninstall()
    if replay.recorded:
        print(f"\n新录制了 {len(replay.recorded)} 个 arXiv 响应，存在 {replay.path}")
    print(f"\n这次花了 ${meter.total():.4f}，评测累计 ${spent_so_far():.3f}")


if __name__ == "__main__":
    main()
