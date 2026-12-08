"""Literature search: PubMed (NCBI E-utilities) and Semantic Scholar, plus citation checking.

Design rules
* Queries are built from a curated topic map (exposure / symptom / condition -> search string), not
  written freely by a model, so a search for "red wine" can't drift into an unrelated literature.
* Every paper is stored with its real identifier (PMID or Semantic Scholar id). Any text that
  cites a paper must cite one of those ids as [PMID:123] / [S2:abc]; `check_citations` removes
  any id that was not actually retrieved, which is the literature version of the numeric slots.
* Evidence level is read from the publication type PubMed assigns (meta-analysis, RCT, ...),
  not guessed from the abstract.
* Network failures fall back to an offline cache of real search results
  (evals/fixtures/research/cache.json), which is also what CI and tests use.

Set SPA_RESEARCH_MODE=offline to never touch the network. SEMANTIC_SCHOLAR_API_KEY is optional
(without it Semantic Scholar often answers 429 and only PubMed is used).
"""
from __future__ import annotations

import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional

import httpx

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
S2_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"
TOOL = "symptom-notebook"
TIMEOUT = 20.0
CACHE_PATH = Path(__file__).resolve().parent.parent / "evals" / "fixtures" / "research" / "cache.json"

CITE_RE = re.compile(r"\[(PMID|S2):([A-Za-z0-9]+)\]")

# Evidence levels, strongest first. Matched against PubMed publication types.
LEVELS = [
    ("meta-analysis", {"Meta-Analysis"}),
    ("systematic review", {"Systematic Review"}),
    ("randomized trial", {"Randomized Controlled Trial"}),
    ("clinical trial", {"Clinical Trial", "Controlled Clinical Trial", "Clinical Trial, Phase II",
                        "Clinical Trial, Phase III"}),
    ("observational study", {"Observational Study", "Comparative Study", "Multicenter Study"}),
    ("review", {"Review"}),
    ("case report", {"Case Reports"}),
]
LEVEL_RANK = {name: i for i, (name, _) in enumerate(LEVELS)}

# topic key -> (plain-language topic, PubMed query, Semantic Scholar query)
# TITLE_TERMS: a paper is kept only if its title mentions one of these (relevance guard; PubMed's
# relevance ranking alone lets in e.g. altitude headache for a barometric-pressure query).
TOPICS: dict[str, tuple[str, str, str]] = {
    "high_exertion": (
        "post-exertional malaise and pacing",
        '("post-exertional malaise"[tiab] OR "post-exertional symptom exacerbation"[tiab]) '
        'AND (pacing[tiab] OR exertion[tiab] OR "energy envelope"[tiab])',
        "post-exertional malaise pacing ME/CFS long COVID",
    ),
    "short_sleep": (
        "short sleep and next-day symptoms",
        '("sleep deprivation"[tiab] OR "short sleep"[tiab] OR "sleep duration"[tiab]) '
        'AND (headache[tiab] OR migraine[tiab] OR fatigue[tiab])',
        "short sleep duration headache migraine trigger",
    ),
    "pressure_drop": (
        "barometric pressure and headache",
        '("barometric pressure"[tiab] OR "atmospheric pressure"[tiab] OR weather[tiab] OR '
        'meteorological[tiab]) AND (headache[tiab] OR migraine[tiab])',
        "barometric pressure change migraine headache",
    ),
    "cycle:perimenstrual": (
        "menstrual cycle and headache",
        '("menstrual migraine"[tiab] OR "menstrually related migraine"[tiab] OR '
        '("menstrual cycle"[tiab] AND headache[tiab]))',
        "menstrual migraine perimenstrual headache estrogen withdrawal",
    ),
    "food:red wine": (
        "red wine and alcohol as headache triggers",
        '("red wine"[tiab] OR alcohol[tiab]) AND (migraine[tiab] OR headache[tiab]) AND trigger*[tiab]',
        "red wine alcohol migraine trigger",
    ),
    "med:magnesium": (
        "magnesium for migraine and fatigue",
        'magnesium[tiab] AND (migraine[tiab] OR fatigue[tiab]) AND (randomized[tiab] OR trial[tiab] OR meta-analysis[pt])',
        "magnesium supplementation migraine fatigue randomized",
    ),
    "med:vitamin d": (
        "vitamin D and chronic symptoms",
        '"vitamin d"[tiab] AND (fatigue[tiab] OR pain[tiab] OR migraine[tiab]) AND (randomized[tiab] OR meta-analysis[pt])',
        "vitamin D supplementation fatigue pain randomized",
    ),
    "med:biotin": (
        "biotin and blood-test interference",
        'biotin[tiab] AND (interference[tiab] OR immunoassay*[tiab] OR "laboratory tests"[tiab])',
        "biotin interference immunoassay laboratory tests",
    ),
    "med:probiotic": (
        "probiotics for abdominal pain and mouth ulcers",
        '(probiotic*[tiab]) AND ("abdominal pain"[tiab] OR "irritable bowel"[tiab] OR aphthous[tiab]) '
        'AND (randomized[tiab] OR meta-analysis[pt] OR "systematic review"[pt])',
        "probiotics abdominal pain irritable bowel randomized meta-analysis",
    ),
    "condition:long covid": (
        "long COVID symptom patterns",
        '("long COVID"[tiab] OR "post-COVID-19 condition"[tiab] OR "post-acute sequelae"[tiab]) '
        'AND (fatigue[tiab] OR "post-exertional"[tiab]) AND (management[tiab] OR pacing[tiab])',
        "long COVID fatigue post-exertional malaise management",
    ),
    "condition:me/cfs": (
        "ME/CFS management",
        '("myalgic encephalomyelitis"[tiab] OR "chronic fatigue syndrome"[tiab]) AND (pacing[tiab] OR management[tiab])',
        "myalgic encephalomyelitis chronic fatigue syndrome pacing management",
    ),
    "condition:endometriosis": (
        "cyclical pelvic pain and endometriosis",
        '(endometriosis[tiab]) AND ("pelvic pain"[tiab] OR dysmenorrhea[tiab] OR "back pain"[tiab]) '
        'AND (diagnosis[tiab] OR "diagnostic delay"[tiab] OR symptoms[tiab])',
        "endometriosis cyclical pelvic pain diagnostic delay symptoms",
    ),
    "condition:autoimmune": (
        "recurrent mouth ulcers with joint pain",
        '("recurrent aphthous"[tiab] OR "oral ulcers"[tiab] OR "oral ulceration"[tiab]) AND (systemic[tiab] OR '
        '"systemic disease"[tiab] OR autoimmune[tiab] OR "differential diagnosis"[tiab])',
        "recurrent oral ulcers arthralgia autoimmune Behcet lupus",
    ),
    "cycle:irregular": (
        "irregular menstrual cycles",
        '("menstrual cycle"[ti] OR "menstrual irregularity"[ti] OR "irregular menstrual"[ti] OR '
        '"abnormal uterine bleeding"[ti]) AND (irregular*[tiab] OR variability[tiab] OR FIGO[tiab])',
        "irregular menstrual cycles FIGO definition evaluation",
    ),
    "condition:migraine": (
        "migraine triggers and prevention",
        'migraine[tiab] AND (trigger*[tiab] OR "lifestyle"[tiab]) AND (prevention[tiab] OR prophylaxis[tiab])',
        "migraine triggers lifestyle prevention",
    ),
}
# Each entry is a list of groups; the title must match at least one term from every group.
SYMPTOM_WORDS = ("headache", "migraine", "fatigue", "pain", "malaise", "symptom")
TITLE_TERMS: dict[str, list[tuple[str, ...]]] = {
    "high_exertion": [("post-exertional", "exertion", "pacing")],
    "short_sleep": [("sleep",), SYMPTOM_WORDS],
    "pressure_drop": [("barometric", "atmospheric", "weather", "meteorolog")],
    "cycle:perimenstrual": [("menstrua",)],
    "food:red wine": [("wine", "alcohol")],
    "med:magnesium": [("magnesium",), SYMPTOM_WORDS],
    "med:vitamin d": [("vitamin d",), SYMPTOM_WORDS],
    "condition:long covid": [("covid", "post-acute", "sars-cov-2")],
    "condition:me/cfs": [("myalgic", "chronic fatigue")],
    "condition:migraine": [("migraine",)],
    "med:biotin": [("biotin",)],
    "med:probiotic": [("probiotic",)],
    "condition:endometriosis": [("endometriosis",)],
    "condition:autoimmune": [("ulcer", "aphth", "stomatitis"), ("systemic", "disease", "autoimmune", "differential",
                                                                "recurrent", "behçet", "behcet")],
    "cycle:irregular": [("irregular", "abnormal uterine bleeding", "figo", "variab")],
}


def title_ok(title: str, groups: list[tuple[str, ...]]) -> bool:
    t = title.lower()
    return all(any(w in t for w in g) for g in groups)


CONDITION_ALIASES = {
    "long covid": "condition:long covid", "post covid": "condition:long covid", "pasc": "condition:long covid",
    "me/cfs": "condition:me/cfs", "mecfs": "condition:me/cfs", "chronic fatigue": "condition:me/cfs",
    "myalgic": "condition:me/cfs", "migraine": "condition:migraine", "headache": "condition:migraine",
    "endometriosis": "condition:endometriosis", "autoimmune": "condition:autoimmune", "lupus": "condition:autoimmune",
}


def topic_for(key: str) -> Optional[tuple[str, str, str]]:
    """Curated topic for an exposure key; foods/meds outside the map get a generic, narrow query."""
    if key in TOPICS:
        return TOPICS[key]
    kind, _, item = key.partition(":")
    if kind in ("food", "med") and item and re.fullmatch(r"[a-z0-9 \-]{2,40}", item):
        TITLE_TERMS.setdefault(key, [(item,), SYMPTOM_WORDS])
        role = "trigger" if kind == "food" else "supplementation"
        return (f"{item} and headache or fatigue",
                f'"{item}"[tiab] AND (migraine[tiab] OR headache[tiab] OR fatigue[tiab])',
                f"{item} {role} migraine headache fatigue")
    return None


def condition_topic(condition: str) -> Optional[str]:
    c = (condition or "").lower()
    return next((v for k, v in CONDITION_ALIASES.items() if k in c), None)


def evidence_level(pubtypes: list[str]) -> str:
    pts = set(pubtypes)
    for name, types in LEVELS:
        if pts & types:
            return name
    return "other study"


def _first_sentence(text: str, limit: int = 320) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    s = m.group(1) if m else text
    return s if len(s) <= limit else s[: limit - 1].rsplit(" ", 1)[0] + "…"


# ----------------------------------------------------------------------------- PubMed
def _abstracts(xml_text: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    root = ET.fromstring(xml_text)
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//PMID") or ""
        parts = art.findall(".//Abstract/AbstractText")
        full = " ".join("".join(p.itertext()) for p in parts)
        concl = next(("".join(p.itertext()) for p in parts
                      if (p.get("Label") or p.get("NlmCategory") or "").upper().startswith("CONCLUSION")), "")
        out[pmid] = {"abstract": full, "conclusion": concl}
    return out


def search_pubmed(query: str, n: int = 4, client: Optional[httpx.Client] = None,
                  title_terms: Optional[list[tuple[str, ...]]] = None) -> list[dict]:
    c = client or httpx.Client(timeout=TIMEOUT)
    base = {"db": "pubmed", "retmode": "json", "tool": TOOL}
    if os.environ.get("NCBI_API_KEY"):
        base["api_key"] = os.environ["NCBI_API_KEY"]
    term = f'({query}) NOT "case reports"[pt]'  # case reports describe one patient; not useful evidence here
    r = c.get(ESEARCH, params=base | {"term": term, "retmax": max(30, n * 6), "sort": "relevance"})
    r.raise_for_status()
    ids = r.json()["esearchresult"]["idlist"]
    if not ids:
        return []
    time.sleep(0.35)  # NCBI asks for <= 3 requests/second without a key
    r = c.get(ESUMMARY, params=base | {"id": ",".join(ids)})
    r.raise_for_status()
    summ = r.json()["result"]
    time.sleep(0.35)
    r = c.get(EFETCH, params={k: v for k, v in base.items() if k != "retmode"}
              | {"id": ",".join(ids), "rettype": "abstract", "retmode": "xml"})
    r.raise_for_status()
    abst = _abstracts(r.text)
    papers = []
    for pmid in ids:
        s = summ.get(pmid)
        if not s or not abst.get(pmid, {}).get("abstract"):
            continue  # no abstract: nothing we can summarize faithfully
        if title_terms and not title_ok(s.get("title", ""), title_terms):
            continue
        pts = s.get("pubtype", [])
        papers.append({
            "source": "pubmed", "ext_id": pmid, "cite": f"PMID:{pmid}",
            "title": s.get("title", "").rstrip("."),
            "authors": [a["name"] for a in s.get("authors", [])[:3]],
            "year": (s.get("pubdate") or "")[:4],
            "venue": s.get("fulljournalname") or s.get("source", ""),
            "pubtypes": pts,
            "level": evidence_level(pts),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "key_sentence": _first_sentence(abst[pmid]["conclusion"] or abst[pmid]["abstract"]),
            "abstract": abst[pmid]["abstract"][:2000],
        })
    papers = papers[:n]  # PubMed relevance order picks the set ...
    papers.sort(key=lambda p: (LEVEL_RANK.get(p["level"], 99), -int(p["year"] or 0)))  # ... strongest first
    return papers


# ----------------------------------------------------------------------------- Semantic Scholar
def search_s2(query: str, n: int = 3, client: Optional[httpx.Client] = None) -> list[dict]:
    c = client or httpx.Client(timeout=TIMEOUT)
    headers = {"x-api-key": os.environ["SEMANTIC_SCHOLAR_API_KEY"]} if os.environ.get("SEMANTIC_SCHOLAR_API_KEY") else {}
    r = c.get(S2_SEARCH, headers=headers, params={
        "query": query, "limit": n * 2,
        "fields": "title,year,venue,authors,abstract,externalIds,url,publicationTypes,citationCount,tldr"})
    r.raise_for_status()
    out = []
    for p in r.json().get("data", []):
        if not p.get("abstract") and not p.get("tldr"):
            continue
        pmid = (p.get("externalIds") or {}).get("PubMed")
        types = p.get("publicationTypes") or []
        level = {"Meta-Analysis": "meta-analysis", "Review": "review", "ClinicalTrial": "clinical trial",
                 "CaseReport": "case report"}
        lv = next((level[t] for t in types if t in level), "other study")
        out.append({
            "source": "semantic_scholar", "ext_id": p["paperId"], "cite": f"S2:{p['paperId']}",
            "pmid": pmid, "title": (p.get("title") or "").rstrip("."),
            "authors": [a["name"] for a in (p.get("authors") or [])[:3]],
            "year": str(p.get("year") or ""), "venue": p.get("venue") or "",
            "pubtypes": types, "level": lv, "citations": p.get("citationCount"),
            "url": p.get("url") or f"https://www.semanticscholar.org/paper/{p['paperId']}",
            "key_sentence": _first_sentence((p.get("tldr") or {}).get("text") or p.get("abstract") or ""),
            "abstract": (p.get("abstract") or "")[:2000],
        })
    return out[:n]


# ----------------------------------------------------------------------------- cache + entry point
def _load_cache() -> dict[str, list[dict]]:
    try:
        return json.loads(CACHE_PATH.read_text())
    except (OSError, ValueError):
        return {}


def search_topic(key: str, mode: Optional[str] = None, client: Optional[httpx.Client] = None) -> dict:
    """Papers for one topic key. Live search first (unless offline), cached results on failure."""
    t = topic_for(key)
    if t is None:
        return {"status": "no_topic", "topic_key": key, "papers": []}
    label, pm_query, s2_query = t
    mode = (mode or os.environ.get("SPA_RESEARCH_MODE", "live")).lower()
    papers: list[dict] = []
    errors: list[str] = []
    origin = "live"
    if mode != "offline":
        try:
            papers += search_pubmed(pm_query, client=client, title_terms=TITLE_TERMS.get(key))
        except (httpx.HTTPError, ValueError, KeyError, ET.ParseError) as e:
            errors.append(f"pubmed: {type(e).__name__}")
        try:
            seen = {p["ext_id"] for p in papers}
            papers += [p for p in search_s2(s2_query, client=client) if p.get("pmid") not in seen]
        except (httpx.HTTPError, ValueError, KeyError) as e:
            errors.append(f"semantic_scholar: {type(e).__name__}")
    if not papers:
        papers = _load_cache().get(key, [])
        origin = "cache"
    return {"status": "ok" if papers else "no_results", "topic_key": key, "topic": label,
            "query": pm_query, "origin": origin, "errors": errors, "papers": papers}


def check_citations(text: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Remove any [PMID:x] / [S2:x] marker that isn't in `allowed` (ids actually retrieved).
    Returns (clean text, list of removed ids)."""
    bad: list[str] = []

    def sub(m: re.Match) -> str:
        cid = f"{m.group(1)}:{m.group(2)}"
        if cid in allowed:
            return m.group(0)
        bad.append(cid)
        return ""

    return CITE_RE.sub(sub, text), bad
