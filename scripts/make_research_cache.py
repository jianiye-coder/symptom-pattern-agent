"""Refresh the offline literature cache used by tests, CI and the no-network fallback.

    python scripts/make_research_cache.py

Runs the curated PubMed queries in spa.research.TOPICS and stores the real results (PMIDs,
titles, publication types, abstract key sentences). Semantic Scholar is skipped so the cache is
reproducible without an API key.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spa import research  # noqa: E402


def main() -> None:
    only = set(sys.argv[1:])  # optional: refresh just these topic keys, keep the rest
    cache = json.loads(research.CACHE_PATH.read_text()) if only and research.CACHE_PATH.exists() else {}
    for key, (_label, query, _s2) in research.TOPICS.items():
        if only and key not in only:
            continue
        papers = research.search_pubmed(query, title_terms=research.TITLE_TERMS.get(key))
        for p in papers:
            p["abstract"] = p["abstract"][:600]  # keep the fixture small
        cache[key] = papers
        print(f"{key}: {len(papers)} papers")
        time.sleep(1)
    research.CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    research.CACHE_PATH.write_text(json.dumps(cache, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
