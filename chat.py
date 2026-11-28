"""一轮问答的完整流程：读历史 → 拼上下文（需要时先压缩）→ 跑 agent → 写入 → 换成显示编号。

网页接口（main.py）和命令行对话（本文件的 __main__）共用 ask 这一个函数。
"""

import argparse
import os
import sys
from uuid import UUID

import psycopg
from dotenv import load_dotenv
from openai import OpenAI

import context
from agent import run_turn
from context import build_history
from conversations import conversation_exists, load_answers, load_citations, load_summary, save_turn
from display import display_mapping, to_display, to_internal
from tools import Citations, ConversationInfo


class ConversationNotFound(Exception):
    pass


def ask(
    conn: psycopg.Connection, client: OpenAI, conversation_id: UUID | None, question: str, web_search: bool = False
) -> dict:
    """web_search：前端的"联网搜索"开关，打开时 Agent 才能去 arXiv 搜。每一轮单独传，用户可以随时切换"""
    if conversation_id is None:
        citations, answers = Citations(), []
    elif conversation_exists(conn, conversation_id):
        citations, answers = load_citations(conn, conversation_id), load_answers(conn, conversation_id)
    else:
        raise ConversationNotFound(conversation_id)

    mapping = display_mapping(answers)  # 到上一轮为止：内部编号 -> 显示编号
    history = build_history(conn, client, conversation_id, mapping, citations)
    # 发给模型的问题：用户写的【k】换回内部编号，再带上轮次标记；存进数据库的是用户的原始输入
    internal_question = to_internal(question, mapping)
    conversation = (
        ConversationInfo(conversation_id, history.turn_index, set(history.window_turns), mapping, history.cited_numbers)
        if conversation_id
        else None
    )
    result = run_turn(
        conn,
        client,
        f"[第 {history.turn_index} 轮] {internal_question}",
        citations=citations,
        history=history.messages,
        conversation=conversation,
        # 存进数据库的原始输入（不带轮次标记）：给 update_memory 判断"这是不是用户自己说的"
        user_messages=[*history.recent_questions, question],
        cited_numbers=history.cited_numbers,
        requirement_texts=history.requirement_texts,
        web_search=web_search,
    )
    # 回答生成之后才写库：中途出错时不会留下一个只有问题、没有回答的对话
    conversation_id, turn_index = save_turn(
        conn, conversation_id, question, result.answer, result.cited, search_results=result.arxiv_results
    )

    # 给用户看的回答和引用列表：换成显示编号（加上这一轮新引用的来源），引用列表按显示编号排列
    mapping = display_mapping(answers + [result.answer])
    return {
        "conversation_id": conversation_id,
        "turn_index": turn_index,
        "question": question,
        "answer": to_display(result.answer, mapping),
        # 回答里用到的来源，前端用 link 跳到 arXiv 原文的对应位置
        "citations": [
            {"number": mapping[n], "arxiv_id": s.arxiv_id, "title": s.title, "section": s.section, "link": s.link, "kind": s.kind}
            for n, s in sorted(result.cited.items(), key=lambda item: mapping[item[0]])
        ],
        # search_arxiv 搜到的全部论文，前端直接显示成卡片；哪几篇相关，看回答里的引用
        "arxiv_results": result.arxiv_results,
        "steps": len(result.steps),
        # 每一步调用了哪些工具：方便排查，以后前端也可以显示"正在检索……"
        "tool_calls": [call for step in result.steps for call in step.tool_calls],
        "seconds": round(result.seconds + history.summary_seconds, 1),
        "compressed_turns": history.compressed,
        "summary_seconds": round(history.summary_seconds, 1),
        "summary_error": history.summary_error,
        # 回答检查（5b）：第一次发现的问题（发现了就重写过一次）、最终回答仍有的问题和警告
        "check_problems": result.check_problems,
        "check_remaining": result.check_remaining,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在命令行里连续对话，每轮显示引用、工具调用、耗时和摘要情况")
    parser.add_argument("--conversation", type=UUID, help="接着一个已有的对话")
    parser.add_argument("--small-window", action="store_true", help="测试用：窗口高低水位改成 800 / 400，几轮就能触发摘要")
    parser.add_argument("--web", action="store_true", help="打开联网搜索：Agent 可以用 search_arxiv 去 arXiv 上找论文")
    parser.add_argument("--log", help="把屏幕上的输出（包括你输入的问题）同时追加写进这个 UTF-8 文件")
    args = parser.parse_args()
    if args.log:
        # 不用 PowerShell 的管道：管道会按控制台编码转码中文，还会扣住没有换行的"你："提示
        log_file = open(args.log, "a", encoding="utf-8")

        class Tee:
            def __init__(self, stream):
                self.stream = stream

            def write(self, text):
                self.stream.write(text)
                log_file.write(text)
                log_file.flush()
                return len(text)

            def flush(self):
                self.stream.flush()

        sys.stdout = Tee(sys.stdout)
    if args.small_window:
        context.WINDOW_HIGH_TOKENS, context.WINDOW_LOW_TOKENS = 800, 400

    load_dotenv()
    print(f"联网搜索：{'打开（Agent 可以去 arXiv 搜）' if args.web else '关闭（加 --web 打开）'}")
    conversation_id = args.conversation
    client = OpenAI()
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        while True:
            try:
                question = input("\n你：").strip()
                if args.log:
                    log_file.write(question + "\n")  # 键盘输入不经过 stdout，单独记一笔
            except (EOFError, KeyboardInterrupt):
                break
            if question in ("exit", "quit", "退出"):
                break
            if not question:
                continue
            r = ask(conn, client, conversation_id, question, web_search=args.web)
            conversation_id = r["conversation_id"]
            print(f"\n{'─' * 20} 第 {r['turn_index']} 轮 · {r['steps']} 步 · {r['seconds']} 秒 {'─' * 20}")
            if r["compressed_turns"]:
                turns = "、".join(str(t) for t in r["compressed_turns"])
                print(f"[摘要] 回答之前，先把第 {turns} 轮压进了摘要，用时 {r['summary_seconds']} 秒")
                # 测试用：看用户的要求压进摘要后还在不在
                summary, _ = load_summary(conn, conversation_id)
                requirements = summary.get("requirements", []) if summary else []
                print("[摘要] 记下的用户要求：" + ("；".join(f"{q['text']}（第 {q['turn']} 轮）" for q in requirements) or "无"))
            if r["summary_error"]:
                print(f"[摘要失败，走了退路] {r['summary_error']}")
            for p in r["check_problems"]:
                print(f"[回答检查] 发现问题，已重写一次：{p}")
            for p in r["check_remaining"]:
                print(f"[回答检查] 最终回答仍有：{p}")
            if r["arxiv_results"]:
                # 前端做出来之前，先在命令行里模拟卡片
                print(f"\n[arXiv 搜索结果] 共 {len(r['arxiv_results'])} 篇：")
                for card in r["arxiv_results"]:
                    mark = " · 已在论文库里" if card["in_library"] else ""
                    print(f"  ┌ {card['year']} · {card['title']}")
                    print(f"  │ {card['authors']} · {card['arxiv_id']}{mark}")
                    print(f"  └ {card['link']}  {card['abstract'][:80]}……")
            print(f"\n助手：\n{r['answer']}")
            if r["citations"]:
                print("\n引用：")
                for c in r["citations"]:
                    print(f"  【{c['number']}】{c['title']} · {c['section']}")
            if r["tool_calls"]:
                print("\n工具调用：")
                for call in r["tool_calls"]:
                    print(f"  {call}")
    print(f"\n对话 id：{conversation_id}")
