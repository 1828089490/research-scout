"""一轮问答的执行循环（ReAct）：调用模型 → 执行工具 → 把结果交回模型，直到模型给出回答。

所有和 OpenAI Responses API 格式有关的代码都在这个文件里；以后换成别家的模型，只需要改这里。
"""

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field

import psycopg
from dotenv import load_dotenv
from openai import OpenAI

from checker import check_answer, length_limit, rewrite_message
from tools import TOOL_SPECS, Citations, ConversationInfo, Source, ToolContext, execute_tool

MAX_STEPS = 6  # 一轮最多调用 6 次模型，和 Onyx 的 MAX_LLM_CYCLES 一致
DEFAULT_REASONING_EFFORT = "low"  # 实测 medium 一轮 17.6 秒、low 8.4 秒，回答质量相近；第 7 步用评测集再确认

# A 区：指令
INSTRUCTIONS = """你是 research-scout，一个帮助用户调研学术论文的助手。用户的论文库里收录了一批 arXiv 论文的全文。

长期记忆：
- 上下文开头"关于用户的长期信息"是用户在以前的对话里说过的，每一轮都要遵守；和这次对话里用户的新说法冲突时，以新说法为准。
- 用户的话里出现下面这些时，调用 update_memory，哪怕用户这一轮主要在问别的问题（这时和检索放在同一步里一起调用）：
  - 自己的研究方向、身份、背景，如"我做的是 RAG 方向""我是 NLP 方向的硕士生"；
  - 用"以后""之后""一直"等说出的偏好，而且没说只限这次对话，如"以后回答都尽量简短""以后都用中文回答"；
  - 纠正或撤销以前的长期偏好，如"我的研究方向改成……了""以后不用限制字数了"。
- 不要调用：只针对这一个问题的要求（"这次列成一张表""这次详细点"）、用户说明只在这次对话里有效的要求、论文里的内容、你自己的推断。
- 调用以后照常回答问题；可以在回答末尾用一句话告诉用户记下了什么。

工作方式：
- 用户在对话里提出的要求（回答的长度、格式、检索范围等），之后每一轮都要遵守，包括已经压进摘要的要求；前后说法不一致时，以后说的为准。
- 先用工具查资料，再回答。论文库里的论文都是英文的，检索语句用英文写。
- 用户提过发表时间的范围（"只看 2023 年以后的"），不论是在这次对话里、摘要里还是长期信息里，每次调用 search_library 和 search_arxiv 都用 year_from、year_to 限定；用户点名要看范围外的某篇论文时除外。"X 年以后""X 年以来"包含 X 年本身，year_from 填 X；"X 年以前"包含 X 年，year_to 填 X。
- 对比多篇论文时，按论文分别检索：每次检索的 arxiv_ids 只填一篇，不要指望一次检索同时覆盖几篇论文。
- 检索到的段落不够完整时，用 read_section 读整节。
- 用户问论文的局限、不足、结论、未来工作时，答案通常在 Limitations、Conclusion、Discussion 这几节。检索结果里没有这几节的内容，就用 read_section 直接读；不知道节号时，section 先填 "Limitations"，工具会返回这篇论文已有的章节列表，再按列表里的节号读。不要用方法和实验章节自己推出局限来代替论文写的局限。
- 追问以前提到过的论文或内容时，先用上下文里已有的原文（"某轮回答引用的原文"，包括 arXiv 摘要）；上下文里没有，就用 read_turns 读那一轮，它会带回当时引用的原文。不要为了找回以前见过的内容重新检索，也不要重新去 arXiv 搜。
- 摘要里只有要点。用户问到已经压进摘要的内容的细节时，先在摘要里找到是哪几轮，再用 read_turns 读原文，不要凭摘要猜。用户说"你之前给的表""你之前说的"这类对话本身的内容，论文库里查不到，不要用 search_library 去找；拿不准是哪一轮时，先读几轮候选，读完还确定不了再问用户。
- 不要重复做同样的检索。
- 用户用"它""这个"等指代前面说过的内容时，结合对话历史来理解。

回答要求：
- 用用户提问的语言回答；中文一律用简体字。
- 来自论文的每个说法，都在句末标注引用编号，格式是【n】，n 是工具结果里的 citation。只能使用工具结果里出现过的编号，不能编造。一个说法有多个来源时写成【1】【3】。
- 只写引用的原文里有的内容：转述时不要加原文没有的限定、细节、比较和排序；数字照原文写，从表格里取数时核对好是哪一行、哪一列。
- 这不是说查到什么就只答什么。回答前对照问题的每一部分：资料不够回答哪一部分，就继续检索或用 read_section 读整节，而不是缩小回答的范围；问"有哪些""列出"这类清单问题时，换几种说法多检索几次，直到能确认清单是完整的。确实查不到的部分，说明还缺什么。
- 你自己的推断、举例和建议要明说是你的看法（如"按这个机制推测……，论文没有这么说"），不要写成论文的结论，也不要给它们标引用编号。
- 对话历史里出现过的编号在整个对话里都有效。但要支撑新的说法，只能用本轮工具结果里的编号，或"某轮回答引用的原文"里给出了原文的编号。
- 答案在图或表里时，说明是哪张图或哪张表，并标注它的编号。
- 资料不足以回答时，直接说明还缺什么。可以补充常识性的背景，但要说明这部分不是来自论文库，也不标编号。"""

# 联网搜索打开时追加到指令末尾（关着时 search_arxiv 不在工具列表里，指令里也不提它）
WEB_SEARCH_ON = """
联网搜索（用户已打开）：
- 论文库里查不到相关内容，或者用户要找库里没有的论文时，用 search_arxiv 去 arXiv 上找。搜到的论文会以卡片的形式直接显示给用户，回答里不要逐篇列出，只说哪几篇和问题相关、为什么，并引用它们摘要的编号。
- 摘要只能说明论文做了什么。回答需要正文才能说清楚（方法细节、实验设置、具体数字）时，用 add_paper 把这篇加进论文库，再用 search_library 或 read_section 查正文；用户要求加入某篇论文时也用 add_paper。每轮最多加 3 篇，一篇约 10 秒，只加真正需要读正文的。"""
WEB_SEARCH_OFF = """
联网搜索（用户没有打开）：
- 论文库里查不到相关论文时如实说明；用户想找库里没有的论文，提示他可以打开联网搜索。
- 用户要求把论文加进论文库时，告诉他必须先打开联网搜索才能加入：加入要从 arXiv 下载论文。不要说已经加入，也不要假装去加。"""

LAST_STEP_REMINDER = "已经到了本轮的最后一步，不能再调用工具。请根据上面已经拿到的资料回答；资料不够的地方，直接说明还缺什么。"

# 转换成 Responses API 要求的工具格式。strict=True：模型给出的参数一定符合 JSON Schema
RESPONSES_TOOLS = [{"type": "function", "strict": True, **spec} for spec in TOOL_SPECS]
WEB_TOOLS = {"search_arxiv", "add_paper"}  # 都要访问 arXiv，只有打开联网搜索时才给模型


def setup_for(web_search: bool) -> tuple[str, list[dict]]:
    """这一轮的指令（A 区）和工具（B 区）。一轮之内每一步都一样，前缀缓存才能命中；
    切换开关的那一轮 A、B 区变了，缓存不命中一次。开关很少切换，可以接受"""
    tools = [t for t in RESPONSES_TOOLS if web_search or t["name"] not in WEB_TOOLS]
    return INSTRUCTIONS + (WEB_SEARCH_ON if web_search else WEB_SEARCH_OFF), tools

CITATION_PATTERN = re.compile(r"【(\d+)】")


@dataclass
class StepLog:
    step: int
    seconds: float
    input_tokens: int
    cached_tokens: int  # 输入里命中 prompt caching 的部分，价格更低、速度更快
    output_tokens: int
    reasoning_tokens: int  # 输出里用于推理的部分，用户看不到，但要计费、要花时间
    tool_calls: list[str]
    # 同样的工具调用，结构化的一份（名字、参数原文、被拒原因）：评测检查参数、统计重复调用时用，不用再解析上面的字符串
    calls: list[dict] = field(default_factory=list)


@dataclass
class TurnResult:
    answer: str
    cited: dict[int, Source]  # 回答里实际用到的编号 -> 来源
    invalid_citations: list[int]  # 回答里出现、但工具从没返回过的编号，说明模型编造了引用
    steps: list[StepLog]
    seconds: float
    check_problems: list[str] = field(default_factory=list)  # 回答检查第一次发现的问题；有的话已经重写过一次
    check_remaining: list[str] = field(default_factory=list)  # 最终回答仍有的问题和警告，只记日志
    arxiv_results: list[dict] = field(default_factory=list)  # search_arxiv 搜到的论文，交给前端显示成卡片


def call_model(client: OpenAI, model: str, items: list, effort: str, last_step: bool, setup: tuple[str, list[dict]]):
    instructions, tools = setup
    return client.responses.create(
        model=model,
        instructions=instructions,
        input=items,
        tools=tools,
        # 最后一步禁止调用工具，逼模型给出回答
        tool_choice="none" if last_step else "auto",
        reasoning={"effort": effort},
        # 不在 OpenAI 那边保存对话：上下文由我们自己拼
        store=False,
        # 要求返回加密的推理内容（"信封"），下一步原样传回，模型就能看到自己之前的思考
        include=["reasoning.encrypted_content"],
    )


def log_step(step: int, seconds: float, response, calls: list) -> StepLog:
    usage = response.usage
    return StepLog(
        step=step,
        seconds=seconds,
        input_tokens=usage.input_tokens,
        cached_tokens=usage.input_tokens_details.cached_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.output_tokens_details.reasoning_tokens,
        tool_calls=[f"{call.name}({call.arguments})" for call in calls],
        calls=[{"name": call.name, "arguments": call.arguments, "error": None} for call in calls],
    )


def answer_text(response) -> str:
    answer = response.output_text
    if not answer.strip():
        # 比如输出长度用完、被截断。这不是模型能自己改正的问题，交给上层处理
        raise RuntimeError(f"模型没有给出回答（status = {response.status}）")
    return answer


def finish(answer: str, citations: Citations, steps: list[StepLog], turn_start: float) -> TurnResult:
    numbers = list(dict.fromkeys(int(n) for n in CITATION_PATTERN.findall(answer)))
    return TurnResult(
        answer=answer,
        cited={n: citations.sources[n] for n in numbers if n in citations.sources},
        invalid_citations=[n for n in numbers if n not in citations.sources],
        steps=steps,
        seconds=time.perf_counter() - turn_start,
    )


def check_and_finish(
    client: OpenAI, model: str, items: list, effort: str, response, citations: Citations,
    steps: list[StepLog], turn_start: float, cited_numbers: set[int], limit: int | None,
    setup: tuple[str, list[dict]],
) -> TurnResult:
    """回答检查（5b）：有问题就交还模型重写一次，不许调用工具；重写后的问题只记进日志，不再重写。"""
    answer = answer_text(response)
    known = set(citations.sources)
    citable = citations.returned_this_turn | cited_numbers
    report = check_answer(answer, known, citable, limit)
    if not report.problems:
        result = finish(answer, citations, steps, turn_start)
        result.check_remaining = report.warnings
        return result

    items.append({"role": "developer", "content": rewrite_message(report.problems)})
    start = time.perf_counter()
    # 重写算额外的一步（可能是第 7 步）：上限 6 步管的是查资料，重写只改写法，所以禁止调用工具
    rewritten = call_model(client, model, items, effort, last_step=True, setup=setup)
    items.extend(rewritten.output)
    steps.append(log_step(len(steps) + 1, time.perf_counter() - start, rewritten, []))
    steps[-1].tool_calls.append("（回答检查后重写）")
    answer = answer_text(rewritten)
    again = check_answer(answer, known, citable, limit)
    result = finish(answer, citations, steps, turn_start)
    result.check_problems = report.problems
    result.check_remaining = again.problems + again.warnings
    return result


def run_turn(
    conn: psycopg.Connection,
    client: OpenAI,
    question: str,
    effort: str = DEFAULT_REASONING_EFFORT,
    citations: Citations | None = None,
    history: list | None = None,
    conversation: ConversationInfo | None = None,
    user_messages: list[str] | None = None,
    cited_numbers: set[int] | None = None,
    requirement_texts: list[str] | None = None,
    web_search: bool = False,
) -> TurnResult:
    """跑一轮问答。

    citations：这个对话以前各轮的编号表；不传表示新对话，编号从 1 开始。
    history：放在当前问题前面的消息（论文库目录、摘要、最近几轮、引用的原文），由 context.py 拼好。
    conversation：read_turns 要用的对话信息；新对话不传。
    user_messages：最近几条用户的原话（含这一轮），update_memory 判断时只看这些；不传就只用这一轮的问题。
    cited_numbers、requirement_texts：回答检查要用，上下文里给了原文的编号和用户的要求（由 context.py 算好）。
    web_search：前端的"联网搜索"开关；打开时模型才能用 search_arxiv。
    """
    model = os.environ["OPENAI_MODEL"]
    if citations is None:
        citations = Citations()
    ctx = ToolContext(conn, client, citations, conversation, user_messages or [question], web_search=web_search)
    setup = setup_for(web_search)
    # 这一轮发给模型的全部内容：历史 + 当前问题，之后每一步往后追加
    items: list = [*(history or []), {"role": "user", "content": question}]
    steps = []
    turn_start = time.perf_counter()

    for step in range(1, MAX_STEPS + 1):
        last_step = step == MAX_STEPS
        if last_step:
            items.append({"role": "developer", "content": LAST_STEP_REMINDER})
        start = time.perf_counter()
        response = call_model(client, model, items, effort, last_step, setup)
        seconds = time.perf_counter() - start

        # 模型这一步的全部输出（推理 + 工具调用）原样放回列表，下一步一起发回去。
        # 推理和紧跟它的工具调用是成对的，少了哪一个 API 都会报错
        items.extend(response.output)
        calls = [item for item in response.output if item.type == "function_call"]
        steps.append(log_step(step, seconds, response, calls))

        if not calls:
            result = check_and_finish(
                client, model, items, effort, response, citations, steps, turn_start,
                cited_numbers or set(), length_limit([*(requirement_texts or []), question]), setup,
            )
            result.arxiv_results = ctx.arxiv_results
            return result

        # 一步里可能同时发起几个工具调用（比如对比两篇论文时各搜一次），逐个执行
        for i, call in enumerate(calls):
            output = execute_tool(ctx, call.name, call.arguments)
            # 工具被拒的原因也记进日志，排查时不用从结果倒推
            result = json.loads(output)
            if "error" in result:
                steps[-1].tool_calls[i] += f"\n      ✗ 被拒：{result['error']}"
                steps[-1].calls[i]["error"] = result["error"]
            elif call.name == "update_memory":
                # 记忆改了什么也记进日志：存没存、为什么，排查漏记、错记时要看
                steps[-1].tool_calls[i] += f"\n      → {result['result']}"
            elif call.name == "search_arxiv":
                found = result["results"]
                in_library = sum(r["in_library"] for r in found)
                steps[-1].tool_calls[i] += f"\n      → {len(found)} 篇，其中 {in_library} 篇已在论文库里"
                if "failed" in result:
                    steps[-1].tool_calls[i] += f"；失败：{'；'.join(result['failed'])}"
            elif call.name == "add_paper":
                for p in result["papers"]:
                    steps[-1].tool_calls[i] += f"\n      → {p['arxiv_id']}：{p['result']}"
            items.append({"type": "function_call_output", "call_id": call.call_id, "output": output})

    # 最后一步 tool_choice="none"，模型不会再调用工具，正常情况下走不到这里
    raise RuntimeError(f"{MAX_STEPS} 步之后模型仍在调用工具")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在命令行里跑一轮问答，打印每一步的工具调用和耗时")
    parser.add_argument("question")
    parser.add_argument("--effort", default=DEFAULT_REASONING_EFFORT, choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--web", action="store_true", help="打开联网搜索（可以用 search_arxiv）")
    args = parser.parse_args()

    load_dotenv()
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        result = run_turn(conn, OpenAI(), args.question, args.effort, web_search=args.web)

    for s in result.steps:
        print(
            f"第 {s.step} 步  {s.seconds:5.1f} 秒  输入 {s.input_tokens}（缓存 {s.cached_tokens}）"
            f"  输出 {s.output_tokens}（推理 {s.reasoning_tokens}）"
        )
        for call in s.tool_calls:
            print(f"    -> {call}")
    print(f"\n共 {len(result.steps)} 步，{result.seconds:.1f} 秒\n")
    print(result.answer)
    print("\n引用：")
    for number, source in result.cited.items():
        print(f"【{number}】{source.title} ({source.arxiv_id})  {source.section}  {source.link or ''}")
    if result.invalid_citations:
        print("警告：回答里有工具没返回过的编号：", result.invalid_citations)
