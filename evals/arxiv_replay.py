"""arXiv 回放：第一次运行时把 arXiv API 的响应存下来，之后原样回放。

只回放 export.arxiv.org 的检索和元数据请求（search_arxiv、fetch_paper）：搜索结果每天在变，不回放就没法和上次比，
也省掉每次请求前 3 秒的限流等待。论文 HTML、PDF 的下载照常走 arxiv_client（data/ 里已经有本地缓存）。
不管回没回放，每个 arXiv 请求都记进 requests：用来检查"关着联网时一次请求都不发"。

存档里只有论文的元数据（标题、作者、摘要），可以提交；论文全文不在这里。
"""

import json
from pathlib import Path

import httpx

import arxiv_client

CASSETTE = Path("evals/cassettes/arxiv.json")


def request_key(url: str, params: dict | None) -> str:
    return url + "?" + json.dumps(params or {}, sort_keys=True, ensure_ascii=False)


class Replay:
    def __init__(self, path: Path = CASSETTE, record: bool = True) -> None:
        self.path = path
        self.record = record  # False：存档里没有的请求直接报错，保证一次网络请求都不发
        self.entries: dict[str, dict] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.requests: list[str] = []  # 自上次 clear 以来的全部 arXiv 请求
        self.recorded: list[str] = []
        self._original = arxiv_client._get

    def install(self) -> None:
        # search_arxiv、fetch_paper、download_* 都在调用时才去模块里找 _get，换掉这一个就全部生效
        arxiv_client._get = self._get

    def uninstall(self) -> None:
        arxiv_client._get = self._original

    def _get(self, url: str, params: dict | None = None, timeout: float = 30) -> httpx.Response:
        key = request_key(url, params)
        self.requests.append(key)
        if not url.startswith(arxiv_client.ARXIV_API_URL):
            return self._original(url, params, timeout)
        if key in self.entries:
            entry = self.entries[key]
            return httpx.Response(
                entry["status"], content=entry["body"].encode("utf-8"), request=httpx.Request("GET", entry["url"])
            )
        if not self.record:
            raise RuntimeError(f"回放存档里没有这个请求：{key}")
        response = self._original(url, params, timeout)
        # 只存成功的响应：失败是临时的，下次应该重新请求，而不是把失败也回放出来
        if response.status_code == 200:
            self.entries[key] = {"status": 200, "url": str(response.url), "body": response.text}
            self.recorded.append(key)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.entries, ensure_ascii=False, indent=1), encoding="utf-8")
        return response
