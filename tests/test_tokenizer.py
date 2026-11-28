"""分词器：文本里有 <|endoftext|> 这类特殊词元的字符串时，数词元、切块都不能报错。不连网、不连数据库。

用法：uv run python tests/test_tokenizer.py
起因：GPT-4 技术报告正文里有 <|endofprompt|>，tiktoken 默认遇到就报错，这篇论文入库失败。
用户的问题、arXiv 摘要、模型的回答里也可能出现这类字符串，所以全项目都从 tokenizer.py 数词元。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tiktoken  # noqa: E402

import chunker  # noqa: E402
import context  # noqa: E402
import conversations  # noqa: E402
import summarizer  # noqa: E402
import tokenizer  # noqa: E402
import tools  # noqa: E402
from chunker import MAX_TOKENS, chunk_segments, split_by_tokens  # noqa: E402
from pdf_parser import Segment  # noqa: E402
from tokenizer import count_tokens, decode, encode  # noqa: E402

passed = 0


def check(name: str, ok: bool, detail="") -> None:
    global passed
    if not ok:
        print(f"✗ {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"✓ {name}")


# cl100k_base 的全部特殊词元
SPECIAL = ["<|endoftext|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|endofprompt|>"]

# 1. 先确认问题真的存在：tiktoken 默认会报错（否则下面的测试测不到东西）
try:
    tiktoken.get_encoding("cl100k_base").encode("a <|endofprompt|> b")
    raised = False
except ValueError:
    raised = True
check("tiktoken 默认遇到特殊词元会报错", raised)

# 2. 数词元：每个特殊词元都当普通文字，不报错
for s in SPECIAL:
    check(f"数词元不报错：{s}", count_tokens(f"问题里提到 {s} 是什么") > 1)

# 3. 当普通文字编码，不会变成一个控制词元；解码回来和原文一样
text = "GPT-4 的提示格式：<|endofprompt|> 之后是回答，<|endoftext|> 表示结束。"
check("编码后再解码和原文一样", decode(encode(text)) == text)
check("不会编码成控制词元", tiktoken.get_encoding("cl100k_base").eot_token not in encode("<|endoftext|>"))

# 4. 一句话超过上限时按词元硬切：切完拼回去和原文一样，每段不超过上限
long = " ".join(f"word{i}" for i in range(600)) + " <|endofprompt|> " + " ".join(f"tail{i}" for i in range(600))
pieces = split_by_tokens(long)
check("硬切：拼回去和原文一样", "".join(pieces) == long)
check("硬切：每段不超过上限", all(count_tokens(p) <= MAX_TOKENS for p in pieces), [count_tokens(p) for p in pieces])

# 5. 整篇切块：含特殊词元的段落照常切出来，字符串保留在块里
segments = [
    Segment("2 Scope", None, "We use the prompt format <|endofprompt|> followed by the answer. It ends with <|endoftext|>."),
    Segment("3 Results", None, "GPT-4 passes a simulated bar exam."),
]
chunks = chunk_segments(segments)
check("整篇切块：切出了块", len(chunks) >= 2, len(chunks))
check("整篇切块：字符串保留在块里", any("<|endofprompt|>" in c.content for c in chunks))

# 6. 各模块用的都是同一个 count_tokens，没有自己再定义一份
for module in (chunker, context, conversations, summarizer, tools):
    check(f"{module.__name__} 用的是 tokenizer.count_tokens", module.count_tokens is tokenizer.count_tokens)

print(f"\n全部通过（{passed} 项）")
