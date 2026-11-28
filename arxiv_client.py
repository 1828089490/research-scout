import re
import xml.etree.ElementTree as ET
from datetime import datetime
import time
from pathlib import Path
import httpx

ARXIV_API_URL = "https://export.arxiv.org/api/query"
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}
PDF_DIR = Path("data/pdfs")
HTML_DIR = Path("data/html")
HTML_SOURCES = [
    "https://arxiv.org/html/{arxiv_id}{version}",  # arXiv 官方 HTML，可以指定版本
    "https://ar5iv.labs.arxiv.org/html/{arxiv_id}",  # 历史论文的 HTML，每篇只有一个版本
]
MIN_INTERVAL_SECONDS = 3.0
_last_request_at = 0.0
# 临时性的失败才重试：超时、连接断开，以及这些状态码（429 请求太频繁，5xx 服务器临时出错）
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3
RETRY_BASE_SECONDS = 5.0


def _wait_for_rate_limit() -> None:
    # arXiv 要求每 3 秒最多 1 次请求：距离上次请求不足 3 秒，就先等一等
    global _last_request_at
    elapsed = time.monotonic() - _last_request_at
    if elapsed < MIN_INTERVAL_SECONDS:
        time.sleep(MIN_INTERVAL_SECONDS - elapsed)
    _last_request_at = time.monotonic()

def _get(url: str, params: dict | None = None, timeout: float = 30) -> httpx.Response:
    # 所有对 arXiv 的请求都走这里：先遵守限流，遇到临时性的失败就等一会儿再试
    # 等待时间按指数增长（5 秒、10 秒），给对方服务器恢复的时间（参照 Onyx 的 retry_builder）
    # 只有 GET 这种重复执行也没有副作用的请求，才能放心地自动重试
    for attempt in range(MAX_ATTEMPTS):
        last_attempt = attempt == MAX_ATTEMPTS - 1
        _wait_for_rate_limit()
        try:
            response = httpx.get(url, params=params, timeout=timeout, follow_redirects=True)
        except httpx.TransportError as e:  # 超时、连接失败等，都是 TransportError 的子类
            if last_attempt:
                raise
            reason = type(e).__name__
        else:
            # 不需要重试的结果（包括 404 这种“确实没有”）直接返回，由调用方判断
            if response.status_code not in RETRY_STATUS_CODES or last_attempt:
                return response
            reason = f"状态码 {response.status_code}"
        delay = RETRY_BASE_SECONDS * 2**attempt
        print(f"  请求失败（{reason}），{delay:.0f} 秒后重试：{url}")
        time.sleep(delay)
    raise AssertionError("不会执行到这里")


def parse_arxiv_id(entry_id: str) -> str:
    # "http://arxiv.org/abs/2005.11401v4"     -> "2005.11401"
    # "http://arxiv.org/abs/hep-th/9901001v1" -> "hep-th/9901001"
    path = entry_id.split("/abs/", 1)[1]
    return re.sub(r"v\d+$", "", path)


def clean_text(text: str) -> str:
    # 把换行和连续空格合并成一个空格
    return " ".join(text.split())


def parse_entry(entry: ET.Element) -> dict:
    pdf_url = None
    for link in entry.findall("atom:link", NS):
        if link.get("title") == "pdf":
            pdf_url = link.get("href")

    doi = entry.find("arxiv:doi", NS)
    journal_ref = entry.find("arxiv:journal_ref", NS)

    return {
        "arxiv_id": parse_arxiv_id(entry.findtext("atom:id", namespaces=NS)),
        "title": clean_text(entry.findtext("atom:title", namespaces=NS)),
        "authors": [a.findtext("atom:name", namespaces=NS) for a in entry.findall("atom:author", NS)],
        "abstract": clean_text(entry.findtext("atom:summary", namespaces=NS)),
        "categories": [c.get("term") for c in entry.findall("atom:category", NS)],
        "published_at": datetime.fromisoformat(entry.findtext("atom:published", namespaces=NS)),
        "updated_at": datetime.fromisoformat(entry.findtext("atom:updated", namespaces=NS)),
        "doi": doi.text if doi is not None else None,
        "journal_ref": clean_text(journal_ref.text) if journal_ref is not None else None,
        "pdf_url": pdf_url,
    }


def search_arxiv(query: str, max_results: int = 5) -> list[dict]:
    response = _get(ARXIV_API_URL, params={"search_query": query, "max_results": max_results})
    response.raise_for_status()
    root = ET.fromstring(response.content)
    return [parse_entry(e) for e in root.findall("atom:entry", NS)]


# 查询语法里的运算符：模型写的关键词里如果碰巧有这些词，不能让它们变成运算符
QUERY_OPERATORS = {"AND", "OR", "ANDNOT", "NOT", "TO"}


def build_search_query(keywords: str, year_from: int | None = None, year_to: int | None = None) -> str | None:
    """把模型写的英文关键词拼成 arXiv 的查询语法；一个可用的关键词都没有时返回 None。

    每个词都要出现（AND），在标题、摘要、作者等所有字段里找（all:）。
    只保留英文字母和数字：连字符、引号、括号在查询语法里有特殊含义，"long-context" 拆成 long、context 两个词。
    年份用 submittedDate 先在 arXiv 那边缩小范围；它按哪个版本的提交时间算，文档没写，
    所以调用方还要按第一版的发表时间（published）再筛一遍。
    """
    words = [w for w in re.split(r"[^0-9A-Za-z]+", keywords) if w and w.upper() not in QUERY_OPERATORS]
    if not words:
        return None
    parts = [f"all:{w}" for w in words]
    if year_from is not None or year_to is not None:
        start = f"{year_from or 1991}01010000"
        end = f"{year_to or 2100}12312359"
        parts.append(f"submittedDate:[{start} TO {end}]")
    return " AND ".join(parts)


def fetch_paper(arxiv_id: str) -> dict | None:
    # 按编号获取一篇论文的元数据；编号不存在或格式不对时返回 None
    response = _get(ARXIV_API_URL, params={"id_list": arxiv_id})
    response.raise_for_status()
    root = ET.fromstring(response.content)
    for entry in root.findall("atom:entry", NS):
        # 出错时 arXiv 也可能返回一个 entry，但它的 id 不是论文地址
        if "/abs/" in (entry.findtext("atom:id", namespaces=NS) or ""):
            return parse_entry(entry)
    return None



def version_suffix(pdf_url: str | None) -> str:
    # "http://arxiv.org/pdf/2305.06983v2" -> "v2"；取不到时返回空字符串
    match = re.search(r"(v\d+)$", pdf_url or "")
    return match.group(1) if match else ""


def download_pdf(arxiv_id: str, pdf_url: str) -> Path:
    # 旧编号里有 "/"（如 hep-th/9901001），不能直接当文件名
    # 缓存文件名带上版本号：论文更新后，新版本是一个新文件，不会被旧缓存挡住
    path = PDF_DIR / f"{arxiv_id.replace('/', '_')}{version_suffix(pdf_url)}.pdf"
    if path.exists():
        return path

    response = _get(pdf_url, timeout=60)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF"):
        raise ValueError(f"{arxiv_id} 下载到的不是 PDF")

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path

def download_html(arxiv_id: str, version: str = "") -> tuple[Path, str] | None:
    # 依次尝试两个来源，都没有就返回 None，由调用方退回到 PDF
    # 返回 (本地文件, 网页地址)；网页地址和块的 anchor 拼起来，就是跳到原文位置的链接
    # version 如 "v2"：缓存文件名和请求地址都带上它，和 PDF 的做法一致
    name = arxiv_id.replace("/", "_") + version
    path = HTML_DIR / f"{name}.html"
    url_path = HTML_DIR / f"{name}.url"
    if path.exists() and url_path.exists():
        return path, url_path.read_text(encoding="utf-8")

    for template in HTML_SOURCES:
        url = template.format(arxiv_id=arxiv_id, version=version)
        response = _get(url, timeout=60)
        # 要有正文段落（ltx_para）才算拿到了论文：转换失败的提示页也有外层的 ltx_document 标记，
        # 但没有正文（实测 ar5iv 上的 hep-th/9711200 就是这样，页面只有 6 KB）
        if response.status_code == 200 and b"ltx_para" in response.content:
            HTML_DIR.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
            # 记下实际的网页地址（跳转后可能带上了版本号，如 .../2305.06983v2）
            url_path.write_text(str(response.url), encoding="utf-8")
            return path, str(response.url)
    return None

if __name__ == "__main__":
    papers = search_arxiv('ti:"retrieval augmented generation"', max_results=1)
    paper = papers[0]
    path = download_pdf(paper["arxiv_id"], paper["pdf_url"])
    print(path, path.stat().st_size, "bytes")
