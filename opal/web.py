"""Web search for chat: Wikipedia (reliable facts) + DuckDuckGo (recent pages). Standard library only, no keys.
Results are untrusted text from the internet: they only ever go into Opal's prompt, never run anything.
Check it on its own (doesn't touch the GPU or pause training):   .venv\\Scripts\\python -m opal.web "your question"
"""
import html, json, re, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

AGENT = {"User-Agent": "Opal/1.0 (local chat app)"}
BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"}


def fetch(url, headers, data=None):
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=8) as r:
        return r.read(2_000_000).decode("utf-8", "replace")


def clean(s):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", s)).split())


def wikipedia(q, n=2):
    d = json.loads(fetch("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(dict(
        action="query", generator="search", gsrsearch=q, gsrlimit=n, prop="extracts|info", inprop="url",
        exintro=1, explaintext=1, exchars=600, format="json")), AGENT))
    pages = sorted(d.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    return [{"title": p["title"], "url": p["fullurl"], "text": clean(p.get("extract", ""))} for p in pages]


def duckduckgo(q, n=4):
    # shortcut: scrapes DuckDuckGo's plain-HTML page (no official API); if they change it, this returns nothing
    page = fetch("https://html.duckduckgo.com/html/", {**BROWSER, "Content-Type": "application/x-www-form-urlencoded"},
                 urllib.parse.urlencode({"q": q}).encode())
    out = []
    for block in page.split('class="result results_links results_links_deep web-result')[1:]:   # skips ads
        a = re.search(r'class="result__a" href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        s = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.S)
        if a and a.group(1).startswith("https://"):
            out.append({"title": clean(a.group(2)), "url": html.unescape(a.group(1)), "text": clean(s.group(1)) if s else ""})
    return out[:n]


def search(q):
    """Up to 6 results; a service that fails or times out is just left out."""
    q = " ".join(q.split())[:300]
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(f, q) for f in (wikipedia, duckduckgo)]
        found = []
        for j in jobs:
            try:
                found += j.result()
            except Exception:
                pass
    seen, results = set(), []
    for r in found:
        if r["url"] not in seen and r["text"]:
            seen.add(r["url"])
            results.append(r)
    return results


def prompt(q, results):
    """The question with the search results after it (question first, so Ultra's difficulty rating reads it)."""
    if not results:
        return q
    lines = "\n".join(f"[{i}] {r['title']} ({r['url']})\n{r['text'][:600]}" for i, r in enumerate(results, 1))
    return f"{q}\n\nWeb search results (they may be out of date or wrong; use them only if they help):\n{lines}"


if __name__ == "__main__":
    rs = search(" ".join(sys.argv[1:]) or "latest Nvidia graphics card")
    assert all(r["url"].startswith("https://") for r in rs)
    for r in rs:
        print(f"- {r['title']}  {r['url']}\n  {r['text'][:120]}")
    print(f"{len(rs)} results")
