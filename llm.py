"""和模型型号有关的小规则，集中在这里：换模型时只看这一个文件。"""


def lowest_effort(model: str) -> str:
    # 写摘要、判断记忆这类辅助请求用最低的推理力度，减少等待。
    # gpt-5 系列最低是 minimal；gpt-6.x 的 Sol、Astra 最低是 low，不接受 minimal（官方模型页 2026-11）
    return "minimal" if model.startswith("gpt-5") else "low"
