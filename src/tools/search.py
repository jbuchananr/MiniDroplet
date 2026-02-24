import os
import urllib.request
import urllib.parse
import json


BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"


def web_search(query: str) -> str:
    """Search the web using the Brave Search API. Returns top results."""
    api_key = os.environ.get("BRAVE_API_KEY", "")
    if not api_key:
        return "Error: BRAVE_API_KEY not set in environment."

    params = urllib.parse.urlencode({"q": query, "count": 5})
    req = urllib.request.Request(
        f"{BRAVE_SEARCH_URL}?{params}",
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": api_key,
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            # Handle gzip if server sends it
            if resp.headers.get("Content-Encoding") == "gzip":
                import gzip
                data = gzip.decompress(resp.read())
            else:
                data = resp.read()
            results = json.loads(data)
    except Exception as e:
        return f"Error searching: {e}"

    web_results = results.get("web", {}).get("results", [])
    if not web_results:
        return f"No results found for: {query}"

    lines = []
    for r in web_results[:5]:
        title = r.get("title", "")
        url = r.get("url", "")
        desc = r.get("description", "")
        lines.append(f"- {title}\n  {url}\n  {desc}")

    return "\n\n".join(lines)
