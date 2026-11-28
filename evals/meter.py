"""评测期间所有 OpenAI 调用的计费：主模型、写摘要、判断记忆、向量化、评委，一个不漏。

做法：给 OpenAI 客户端换一个带 response 钩子的 httpx 客户端，每个响应回来时读出 usage 记一笔。
不用改项目里任何调用 OpenAI 的代码，换成别的模型也照样算得出来（价格表里要有这个模型）。
"""

from dataclasses import dataclass

# 每百万词元的美元：输入、命中缓存的输入、输出（OpenAI 价格页，2026 年 11 月）
PRICES = {
    "gpt-6.1-sol": (2.00, 0.10, 10.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5-mini": (0.25, 0.025, 2.00),
    "text-embedding-3-small": (0.02, 0.02, 0.0),
}


class BudgetExceeded(Exception):
    pass


def price_for(model: str) -> tuple[float, float, float] | None:
    # 响应里的型号可能带日期后缀（如 gpt-6.1-sol-2026-09-30），按最长的前缀匹配
    matches = [name for name in PRICES if model.startswith(name)]
    return PRICES[max(matches, key=len)] if matches else None


def cost(model: str, input_tokens: int, cached_tokens: int, output_tokens: int) -> float | None:
    price = price_for(model)
    if price is None:
        return None
    p_input, p_cached, p_output = price
    return ((input_tokens - cached_tokens) * p_input + cached_tokens * p_cached + output_tokens * p_output) / 1e6


@dataclass
class Call:
    model: str
    endpoint: str  # responses 或 embeddings
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    usd: float | None  # None：价格表里没有这个型号


def parse_usage(endpoint: str, data: dict) -> Call:
    model = data.get("model", "?")
    usage = data.get("usage") or {}
    if endpoint == "embeddings":
        tokens = usage.get("prompt_tokens", 0)
        return Call(model, endpoint, tokens, 0, 0, cost(model, tokens, 0, 0))
    input_tokens = usage.get("input_tokens", 0)
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    return Call(model, endpoint, input_tokens, cached, output_tokens, cost(model, input_tokens, cached, output_tokens))


class Meter:
    def __init__(self) -> None:
        self.calls: list[Call] = []

    def client(self):
        from openai import DefaultHttpxClient, OpenAI

        # DefaultHttpxClient 保留 OpenAI SDK 默认的超时和连接设置，只多挂一个钩子
        return OpenAI(http_client=DefaultHttpxClient(event_hooks={"response": [self._record]}))

    def _record(self, response) -> None:
        path = response.request.url.path
        endpoint = "embeddings" if path.endswith("/embeddings") else "responses" if path.endswith("/responses") else None
        if endpoint is None or response.status_code != 200:
            return  # 出错的请求没有 usage，也不计费
        response.read()  # 钩子运行时响应体还没读，要先读出来；SDK 之后再读时用的是缓存
        self.calls.append(parse_usage(endpoint, response.json()))

    def mark(self) -> int:
        return len(self.calls)

    def since(self, mark: int) -> dict:
        calls = self.calls[mark:]
        unknown = sorted({c.model for c in calls if c.usd is None})
        return {
            "usd": round(sum(c.usd or 0 for c in calls), 5),
            "calls": len(calls),
            "input_tokens": sum(c.input_tokens for c in calls if c.endpoint == "responses"),
            "cached_tokens": sum(c.cached_tokens for c in calls),
            "output_tokens": sum(c.output_tokens for c in calls),
            "embedding_tokens": sum(c.input_tokens for c in calls if c.endpoint == "embeddings"),
            "models": sorted({c.model for c in calls}),  # 响应里写的实际型号
            "unknown_models": unknown,
        }

    def total(self) -> float:
        return sum(c.usd or 0 for c in self.calls)
