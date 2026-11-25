"""引用编号的显示转换。

内部编号给模型和程序用：一轮里检索到的每个块都会分到一个号，所以有很多号从来没被回答引用过，
而且按检索排名分配，回答里看起来是乱序的。数据库里存的、上下文里给模型看的都是内部编号。

显示编号给用户看：只给回答里真正引用过的来源编号，在整个对话里按第一次被引用的顺序排成 1、2、3……
同一个来源在后面的回答里再被引用，显示的还是同一个号，所以用户可以说"【2】的原文是什么"。
对应关系完全由这个对话里各轮的原始回答决定，不用另外存，需要时重新算一遍即可。
"""

import re

ANSWER_CITATION = re.compile(r"【(\d+)】")
# 用户输入时可能用中文输入法打出【2】，也可能是英文的 [2]
QUESTION_CITATION = re.compile(r"[【\[](\d+)[】\]]")


def display_mapping(answers: list[str]) -> dict[int, int]:
    # 内部编号 -> 显示编号。answers 按轮次从早到晚排列
    mapping: dict[int, int] = {}
    for answer in answers:
        for match in ANSWER_CITATION.finditer(answer):
            number = int(match.group(1))
            if number not in mapping:
                mapping[number] = len(mapping) + 1
    return mapping


def to_display(answer: str, mapping: dict[int, int]) -> str:
    # 原始回答里的内部编号换成显示编号；mapping 要包含这一轮的回答
    return ANSWER_CITATION.sub(lambda m: f"【{mapping.get(int(m.group(1)), m.group(1))}】", answer)


def to_internal(question: str, mapping: dict[int, int]) -> str:
    # 用户问题里的【k】指的是显示的第 k 个来源，换回内部编号再交给模型
    reverse = {shown: number for number, shown in mapping.items()}

    def replace(match: re.Match) -> str:
        shown = int(match.group(1))
        # 没有这个显示编号：可能不是在指引用，原样保留
        return f"【{reverse[shown]}】" if shown in reverse else match.group(0)

    return QUESTION_CITATION.sub(replace, question)
