"""回答检查（第 5 步 5b）：主模型给出最终回答后、返回给用户之前，由程序检查一遍，不调用模型。

发现问题时，agent.py 把问题交还给模型重写一次（不许调用工具）；重写后还有问题就照常返回，问题记进日志。
这里只放检查本身，都是纯函数：不连数据库、不调用模型，方便测试。

检查什么：
- 编造的编号：回答里的【n】在这个对话的编号表里根本不存在（要重写）
- 格式不对的引用标记：【后面不是数字，比如"【引用：……】"（要重写）
- 过度引用：一句话后面挂了超过 3 个编号（要重写）
- 字数：用户明确写过"不超过 N 字"，回答超出 10% 以上（要重写）
- 看不到原文的编号：编号存在，但原文这一轮不在上下文里（只记警告，见 check_answer 的说明）
"""

import re
from dataclasses import dataclass, field

CITATION = re.compile(r"【(\d+)】")
# 【后面不是"数字】"的，都算格式不对：【引用：……】、【1、3】、【１】（全角数字）
BAD_MARK = re.compile(r"【(?!\d+】)[^】\n]{0,40}】")
MAX_CITATIONS_PER_SENTENCE = 3
# 字数允许超出 10%：程序数的字数和用户心里的"字"不完全一样，差一点不值得多花一步重写
LENGTH_TOLERANCE = 1.1
# 只认带数字的字数要求；"尽量简短"这种程序判断不了，不检查
LIMIT_PATTERNS = [
    re.compile(r"(?:不超过|不要超过|别超过|不多于|少于|控制在|最多)\s*(\d+)\s*个?字"),
    re.compile(r"(\d+)\s*个?字(?:以内|之内|以下)"),
]
SENTENCE_END = re.compile(r"[。！？!?；;\n]")


@dataclass
class CheckReport:
    problems: list[str] = field(default_factory=list)  # 要交还模型重写的
    warnings: list[str] = field(default_factory=list)  # 只记进日志的


def length_limit(texts: list[str]) -> int | None:
    """从用户的要求里找字数上限。texts 按从旧到新排列，后出现的为准；没有带数字的要求就返回 None。"""
    limit = None
    for text in texts:
        for pattern in LIMIT_PATTERNS:
            for match in pattern.finditer(text):
                limit = int(match.group(1))
    return limit


def count_chars(answer: str) -> int:
    """估算回答的字数：一个汉字算一个字，一个英文单词或一个数字算一个字；引用编号、标点、Markdown 符号不算。"""
    text = CITATION.sub("", answer)
    return len(re.findall(r"[一-鿿]", text)) + len(re.findall(r"[A-Za-z0-9]+(?:[.\-'][A-Za-z0-9]+)*", text))


def segments(answer: str) -> list[str]:
    # 按句末标点和换行切成句子；表格的一行再按单元格切开，否则一行里各列的引用会被算到一句话上
    parts = []
    for sentence in SENTENCE_END.split(answer):
        parts.extend(sentence.split("|") if "|" in sentence else [sentence])
    return parts


def check_answer(answer: str, known: set[int], citable: set[int], limit: int | None) -> CheckReport:
    """known：这个对话编号表里所有的编号；citable：这一轮能看到原文的编号（本轮工具返回的 + 上下文里给了原文的）。

    "看不到原文的编号"只记警告、不要求重写：摘要里的结论本来就带着以前的编号，
    模型复述以前的结论时沿用它们是合理的；强行重写会误伤。先在日志里看它出现得多不多，第 7 步再决定。
    """
    report = CheckReport()
    numbers = sorted({int(n) for n in CITATION.findall(answer)})

    fabricated = [n for n in numbers if n not in known]
    if fabricated:
        report.problems.append(
            f"编号 {'、'.join(f'【{n}】' for n in fabricated)} 在这个对话里不存在，是编造的。"
            "删掉它们，或者换成工具结果里真实的编号；找不到出处的说法，说明它不是来自论文库。"
        )

    bad_marks = list(dict.fromkeys(BAD_MARK.findall(answer)))
    if bad_marks:
        report.problems.append(
            f"出现了格式不对的引用标记：{'、'.join(bad_marks)}。引用只能写成【数字】，比如【3】；不是引用就去掉【】。"
        )

    crowded = []
    for part in segments(answer):
        cited = list(dict.fromkeys(CITATION.findall(part)))
        if len(cited) > MAX_CITATIONS_PER_SENTENCE:
            crowded.append(f"“{part.strip()[:30]}……”后面有 {len(cited)} 个编号")
    if crowded:
        report.problems.append(
            f"这些句子挂的编号太多：{'；'.join(crowded)}。每句只保留真正直接支撑它的编号，最多 {MAX_CITATIONS_PER_SENTENCE} 个。"
        )

    if limit is not None:
        chars = count_chars(answer)
        if chars > limit * LENGTH_TOLERANCE:
            report.problems.append(
                f"回答约 {chars} 字，超过了用户要求的 {limit} 字，请压缩到 {limit} 字以内，保留最重要的内容和引用编号。"
                "如果用户这一轮明确要求了不同的长度（比如“这次详细讲讲”），以这一轮的要求为准，保持原来的长度。"
            )

    unseen = [n for n in numbers if n in known and n not in citable]
    if unseen:
        report.warnings.append(f"编号 {'、'.join(map(str, unseen))} 的原文这一轮不在上下文里")
    return report


def rewrite_message(problems: list[str]) -> str:
    # 交还模型重写时追加的消息
    lines = "\n".join(f"- {p}" for p in problems)
    return f"回答检查发现了下面的问题。请改正后，重新给出完整的回答（不要调用工具，不要提到这次检查）：\n{lines}"
