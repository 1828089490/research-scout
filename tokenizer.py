"""全项目共用的分词器：数词元、按词元硬切。

用 cl100k_base（text-embedding-3-small 的分词方式）。主模型实际的分词方式不同，
但切块、滑动窗口和各种上限只需要近似值；cl100k_base 已经预下载进 Docker 镜像，运行时不用联网。
单独放一个模块，chunker、conversations、tools 都从这里 import，不会出现循环 import。
"""

import tiktoken

ENCODING = tiktoken.get_encoding("cl100k_base")


def encode(text: str) -> list[int]:
    # 论文正文、用户问题、arXiv 摘要里都可能出现 <|endoftext|> 这类特殊词元的字符串
    # （GPT-4 技术报告里就有 <|endofprompt|>）。tiktoken 默认遇到就报错，
    # 这里把它们当普通文字：我们只数词元、切文字，从不把词元编号发给模型。Onyx 的 compaction.py 也这样做
    return ENCODING.encode(text, disallowed_special=())


def decode(tokens: list[int]) -> str:
    return ENCODING.decode(tokens)


def count_tokens(text: str) -> int:
    return len(encode(text))
