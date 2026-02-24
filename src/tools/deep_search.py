import urllib.request
import re
from datetime import datetime

from bs4 import BeautifulSoup

from src.tools.search import web_search
from src.model import generate_text, count_tokens

# Max tokens of page text to process per URL
MAX_PAGE_TOKENS = 6000
# Chunk size for per-chunk extraction
CHUNK_TOKEN_SIZE = 2000
# How many search result URLs to fetch
MAX_URLS_TO_FETCH = 3

EXTRACT_SYSTEM = "Extract only the facts relevant to the user's query. Be concise. Output just the key facts as short bullet points. If nothing is relevant, say 'No relevant information.'"

SUFFICIENCY_SYSTEM = "You are a search quality judge. Given a user's query and search result snippets, determine if the snippets contain enough specific information to fully answer the query. Reply with ONLY 'yes' or 'no'."


def get_date_context() -> str:
    """Return the current date/time string for search context."""
    return datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")


def check_snippets_sufficient(query: str, snippets: str) -> bool:
    """Ask the model whether search snippets are enough to answer the query."""
    now = get_date_context()
    messages = [
        {"role": "system", "content": SUFFICIENCY_SYSTEM},
        {"role": "user", "content": f"Current date/time: {now}\n\nQuery: {query}\n\nSearch snippets:\n{snippets}\n\nDo these snippets contain enough specific detail to fully answer the query? Reply ONLY 'yes' or 'no'."},
    ]
    response = generate_text(messages, max_tokens=8).strip().lower()
    is_sufficient = response.startswith("yes")
    print(f"[search] Snippets sufficient? Model said: {repr(response)} -> {is_sufficient}")
    return is_sufficient


def fetch_page_text(url: str) -> str:
    """Fetch a URL and extract plain text from the HTML using BeautifulSoup."""
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"
        })
        with urllib.request.urlopen(req, timeout=10) as resp:
            content_type = resp.headers.get("Content-Type", "")
            if "html" not in content_type:
                return ""
            html = resp.read().decode("utf-8", errors="ignore")
    except Exception as e:
        return f"[Error fetching {url}: {e}]"

    soup = BeautifulSoup(html, "html.parser")

    # Remove non-content elements
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "svg", "iframe", "aside"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def chunk_text(text: str, chunk_size: int = CHUNK_TOKEN_SIZE) -> list[str]:
    """Split text into chunks of approximately chunk_size tokens."""
    words = text.split()
    chunks = []
    current = []
    current_tokens = 0

    for word in words:
        word_tokens = max(1, len(word) // 4 + 1)
        if current_tokens + word_tokens > chunk_size and current:
            chunks.append(" ".join(current))
            current = []
            current_tokens = 0
        current.append(word)
        current_tokens += word_tokens

    if current:
        chunks.append(" ".join(current))
    return chunks


def extract_from_chunk(query: str, chunk: str) -> str:
    """Use the model to extract relevant info from a single text chunk."""
    now = get_date_context()
    messages = [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": f"Current date/time: {now}\n\nQuery: {query}\n\nText:\n{chunk}"},
    ]
    return generate_text(messages, max_tokens=256)


def deep_extract(query: str, search_results: str) -> str:
    """Stage 2: Fetch pages from search results and extract detailed info."""
    urls = re.findall(r"https?://\S+", search_results)[:MAX_URLS_TO_FETCH]
    if not urls:
        return search_results

    print(f"[search] Deep stage: fetching {len(urls)} pages")

    all_extractions = []
    sufficient = False
    for i, url in enumerate(urls):
        if sufficient:
            break
        print(f"[search] Fetching page {i + 1}/{len(urls)}: {url}")
        page_text = fetch_page_text(url)
        if not page_text or page_text.startswith("[Error"):
            print(f"[search] Skipping {url}: {page_text[:100] if page_text else 'empty'}")
            continue

        tokens = count_tokens(page_text)
        if tokens > MAX_PAGE_TOKENS:
            ratio = MAX_PAGE_TOKENS / tokens
            page_text = page_text[:int(len(page_text) * ratio)]
            print(f"[search] Truncated page from {tokens} to ~{MAX_PAGE_TOKENS} tokens")
        else:
            print(f"[search] Page has {tokens} tokens")

        chunks = chunk_text(page_text)
        print(f"[search] Processing {len(chunks)} chunks")

        for j, chunk in enumerate(chunks):
            extraction = extract_from_chunk(query, chunk)
            cleaned = extraction.strip()
            if cleaned and "no relevant information" not in cleaned.lower():
                all_extractions.append(cleaned)
                print(f"[search] Chunk {j + 1}: extracted {len(cleaned)} chars")

                # Check if we have enough info after each extraction
                collected = "\n".join(f"- {e}" for e in all_extractions)
                if check_snippets_sufficient(query, collected):
                    print(f"[search] Sufficient info collected after chunk {j + 1} of page {i + 1}. Short-circuiting.")
                    sufficient = True
                    break
            else:
                print(f"[search] Chunk {j + 1}: no relevant info")

    if not all_extractions:
        return f"Search results (could not extract detailed info from pages):\n{search_results}"

    combined = "\n".join(f"- {e}" for e in all_extractions)

    combined_tokens = count_tokens(combined)
    if combined_tokens > 800:
        print(f"[search] Summarizing {combined_tokens} tokens of extractions")
        messages = [
            {"role": "system", "content": "Summarize the following research findings into a concise answer. Keep only the most important facts. Be brief."},
            {"role": "user", "content": f"Query: {query}\n\nFindings:\n{combined}"},
        ]
        combined = generate_text(messages, max_tokens=512)

    return combined


def search(query: str) -> str:
    """Unified search tool with two stages:

    Stage 1: Quick web search (snippets only).
             Ask the model if snippets are sufficient to answer the query.
    Stage 2: If not sufficient, fetch actual pages, chunk, extract, and distill.

    Returns a concise answer either way.
    """
    print(f"[search] Starting for query: {query}")

    # Stage 1: Quick search
    snippets = web_search(query)
    if snippets.startswith("Error") or snippets.startswith("No results"):
        return snippets

    print(f"[search] Got snippets ({count_tokens(snippets)} tokens). Checking sufficiency...")

    # Ask model: are these snippets enough?
    if check_snippets_sufficient(query, snippets):
        print(f"[search] Snippets sufficient. Returning quick results.")
        return snippets

    # Stage 2: Deep extraction
    print(f"[search] Snippets insufficient. Escalating to deep extraction...")
    result = deep_extract(query, snippets)
    print(f"[search] Done. Returning {count_tokens(result)} tokens")
    return result
