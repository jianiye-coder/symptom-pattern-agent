"""Free-text log -> validated structured Entry.

Two backends behind one function:
  * rule-based parser (used in mock/offline mode; deterministic, no network)
  * LLM JSON extraction, validated by Pydantic, with one repair retry on validation error
"""
from __future__ import annotations

import datetime as dt
import json
import re
from typing import Optional

from pydantic import ValidationError

from .llm import LLMClient, MockLLM
from .models import SYMPTOM_SYNONYMS, Entry, ExtractedEntry, normalize_name
from .taxonomy import NOTHING_UNUSUAL, PERIOD_START, ZH_NEGATIONS, ZH_SYNONYMS

PRESENT_DEFAULT = 4  # severity for a symptom that is mentioned but not scored

KNOWN_FOODS = [
    "red wine", "white wine", "wine", "beer", "alcohol", "coffee", "espresso", "tea", "chocolate", "cheese",
    "pasta", "pizza", "bread", "rice", "salad", "chicken", "fish", "salmon", "eggs", "oatmeal", "soup",
    "sugar", "ice cream", "dairy", "gluten", "curry", "sushi", "burger", "fries", "yogurt", "fruit", "steak",
]
KNOWN_MEDS = [
    "magnesium", "vitamin d", "vitamin b12", "b12", "multivitamin", "coq10", "melatonin", "ibuprofen",
    "acetaminophen", "paracetamol", "ldn", "low dose naltrexone", "antihistamine", "electrolytes", "iron",
    "omega-3", "fish oil", "sumatriptan", "propranolol", "nac",
    "biotin", "probiotics", "probiotic", "vitamin c", "vitamin b complex", "b complex", "vitamin e", "zinc",
    "folic acid", "collagen", "calcium",
    # skin: topical and systemic treatments for eczema / atopic dermatitis
    "hydrocortisone", "topical steroid", "steroid cream", "steroid ointment", "tacrolimus", "protopic",
    "pimecrolimus", "elidel", "crisaborole", "ruxolitinib cream", "opzelura", "dupilumab", "dupixent",
    "moisturizer", "moisturiser", "emollient", "cetirizine", "loratadine", "fexofenadine",
]
MED_ALIASES = {"b12": "vitamin b12", "low dose naltrexone": "ldn", "paracetamol": "acetaminophen", "fish oil": "omega-3",
               "probiotics": "probiotic", "b complex": "vitamin b complex",
               "steroid cream": "topical steroid", "steroid ointment": "topical steroid", "protopic": "tacrolimus",
               "elidel": "pimecrolimus", "opzelura": "ruxolitinib cream", "dupixent": "dupilumab",
               "moisturiser": "moisturizer", "emollient": "moisturizer"}
# Chinese supplement / medication names -> canonical English name
ZH_MEDS = {"益生菌": "probiotic", "生物素": "biotin", "维生素c": "vitamin c", "维生素d": "vitamin d", "维生素b12": "vitamin b12",
           "复合维生素b": "vitamin b complex", "维生素b": "vitamin b complex", "复合维生素": "multivitamin",
           "维生素e": "vitamin e", "镁": "magnesium", "锌": "zinc", "铁剂": "iron", "补铁": "iron", "鱼油": "omega-3",
           "褪黑素": "melatonin", "叶酸": "folic acid", "胶原蛋白": "collagen", "钙片": "calcium", "布洛芬": "ibuprofen",
           "激素药膏": "topical steroid", "激素膏": "topical steroid", "氢化可的松": "hydrocortisone",
           "他克莫司": "tacrolimus", "吡美莫司": "pimecrolimus", "保湿霜": "moisturizer", "润肤霜": "moisturizer",
           "润肤乳": "moisturizer", "达必妥": "dupilumab", "度普利尤单抗": "dupilumab", "抗组胺": "antihistamine",
           "西替利嗪": "cetirizine", "氯雷他定": "loratadine"}
WORD_NUM = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10,
}
EXERTION_WORDS = [
    (r"\b(marathon|hike|hiked|hiking|long run|gym|moved house|moving boxes|deep clean\w*|cleaned the whole)\b", 8),
    (r"\b(ran|run|jog\w*|cycl\w*|bike ride|swim\w*|lots of walking|walked a lot|busy day|long walk|errands all day)\b", 7),
    (r"\b(short walk|light (yoga|stretch\w*)|errand)\b", 4),
    (r"\b(stayed in bed|bed all day|couch day|resting|rested|didn'?t leave the house)\b", 1),
]
INTENSITY = {"mild": 3, "slight": 2, "a bit of": 3, "some": 4, "moderate": 5, "bad": 7, "severe": 8,
             "awful": 8, "terrible": 9, "crushing": 9, "horrible": 9}

_SYM_NAMES = sorted(SYMPTOM_SYNONYMS, key=len, reverse=True)
_SYM_ALT = "|".join(re.escape(s) for s in _SYM_NAMES)


def _num(tok: str) -> float:
    tok = tok.lower()
    return float(WORD_NUM[tok]) if tok in WORD_NUM else float(tok)


def _sym_alt(extra: tuple[str, ...]) -> tuple[str, dict[str, str]]:
    """Regex alternation over built-in symptom names plus the user's own (e.g. 'cheilitis', 'lip swelling')."""
    names = dict(SYMPTOM_SYNONYMS)
    for x in extra:
        k = re.sub(r"\s+", " ", x.strip().lower())
        if k and re.fullmatch(r"[a-z][a-z \-']{1,40}", k):
            names.setdefault(k, normalize_name(k))
    return "|".join(re.escape(s) for s in sorted(names, key=len, reverse=True)), names


def rule_extract(text: str, extra_symptoms: tuple[str, ...] = ()) -> ExtractedEntry:
    t = " " + text.lower().replace("’", "'") + " "
    symptoms: dict[str, int] = {}
    alt, syn = _sym_alt(tuple(extra_symptoms))
    # "fatigue 7/10", "fatigue: 7", "fatigue was 7", "brain fog at 5"
    for m in re.finditer(rf"\b({alt})\b\s*(?:was|is|at|of|:|=|-)?\s*(\d{{1,2}})(?:\s*/\s*10)?\b", t):
        v = int(m.group(2))
        if v <= 10:
            symptoms.setdefault(syn[m.group(1)], v)
    # "7/10 fatigue"
    for m in re.finditer(rf"\b(\d{{1,2}})\s*/\s*10\s+({alt})\b", t):
        symptoms.setdefault(syn[m.group(2)], int(m.group(1)))
    # "severe headache", "mild fatigue"
    for m in re.finditer(rf"\b({'|'.join(INTENSITY)})\s+({alt})\b", t):
        symptoms.setdefault(syn[m.group(2)], INTENSITY[m.group(1)])
    # "no headache"
    for m in re.finditer(rf"\bno\s+({alt})\b", t):
        symptoms.setdefault(syn[m.group(1)], 0)

    sleep: Optional[float] = None
    m = re.search(
        r"\b(?:slept|sleep(?:ing)?|got)\s*(?:was|for|about|around|only|just|:)?\s*(?:about|around|only|just)?\s*"
        r"(\d+(?:\.\d+)?|" + "|".join(WORD_NUM) + r")\s*(?:h\b|hrs?\b|hours?\b)",
        t,
    ) or re.search(r"\b(\d+(?:\.\d+)?)\s*(?:h|hrs?|hours?)\s+(?:of\s+)?sleep\b", t)
    if m:
        sleep = _num(m.group(1))

    exertion: Optional[int] = None
    m = re.search(r"\b(?:exertion|activity|activity level)\s*(?:was|:|=|-)?\s*(\d{1,2})(?:\s*/\s*10)?\b", t)
    if m and int(m.group(1)) <= 10:
        exertion = int(m.group(1))
    else:
        m = re.search(r"\b(\d{1,2}(?:[.,]\d)?)\s*k\s*steps\b|\b(\d{4,5})\s*steps\b", t)
        if m:
            steps = float(m.group(1).replace(",", ".")) * 1000 if m.group(1) else float(m.group(2))
            exertion = 9 if steps >= 15000 else 7 if steps >= 10000 else 5 if steps >= 6000 else 3 if steps >= 3000 else 1
        else:
            for rx, lvl in EXERTION_WORDS:
                if re.search(rx, t):
                    exertion = lvl
                    break

    foods: list[str] = []
    for f in KNOWN_FOODS:
        if re.search(rf"\b{re.escape(f)}\b", t) and not any(f in g for g in foods):
            foods.append(f)
    meds: list[str] = []
    for med in KNOWN_MEDS:
        if re.search(rf"\b{re.escape(med)}\b", t):
            canon = MED_ALIASES.get(med, med)
            if canon not in meds and not any(canon in x for x in meds):
                meds.append(canon)
    low_text = text.lower()
    for zh in sorted(ZH_MEDS, key=len, reverse=True):
        canon = ZH_MEDS[zh]
        if zh in low_text and canon not in meds and not any(canon in x for x in meds):
            if not (zh == "维生素b" and "维生素b12" in low_text):
                meds.append(canon)
    if "multivitamin" in meds and any(m.startswith("vitamin b complex") for m in meds) and "复合维生素b" in low_text:
        meds.remove("multivitamin")
    unrated: list[str] = []
    # symptoms named without a score ("tongue blister", "back ache"): present, default severity
    for m in re.finditer(rf"\b({alt})\b", t):
        key = syn[m.group(1)]
        if key not in symptoms and not re.search(r"\b(no|not|without|less)\s+$", t[max(0, m.start() - 9):m.start()]):
            symptoms[key] = PRESENT_DEFAULT
            unrated.append(key)
    zh_sym, zh_sleep = _zh_extract(text)
    for k, v in zh_sym.items():
        if k not in symptoms:
            symptoms[k] = PRESENT_DEFAULT if v is None else v
            if v is None:
                unrated.append(k)
    if sleep is None:
        sleep = zh_sleep
    low = text.lower()
    return ExtractedEntry(symptoms=symptoms, sleep_hours=sleep, exertion=exertion, foods=foods, meds=meds,
                          notes=text.strip()[:500], unrated=unrated,
                          period_started=any(p in low for p in PERIOD_START),
                          nothing_unusual=not symptoms and any(p in low for p in NOTHING_UNUSUAL))


ZH_NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
          "半": 0.5}


def _zh_num(tok: str) -> Optional[float]:
    if re.fullmatch(r"\d+(?:\.\d+)?", tok):
        return float(tok)
    if tok.endswith("半") and tok[:-1] in ZH_NUM:
        return ZH_NUM[tok[:-1]] + 0.5
    return float(ZH_NUM[tok]) if tok in ZH_NUM else None


def _zh_extract(text: str) -> tuple[dict[str, Optional[int]], Optional[float]]:
    """Chinese symptom names (no word boundaries in Chinese, so plain substring search, longest first),
    an optional score right after ("头痛6", "胃疼 5分"), and negation right before ("没有头痛" -> 0)."""
    out: dict[str, Optional[int]] = {}
    taken: list[tuple[int, int]] = []
    for name in sorted(ZH_SYNONYMS, key=len, reverse=True):
        for m in re.finditer(re.escape(name), text):
            a, b = m.span()
            if any(a < y and x < b for x, y in taken):
                continue
            taken.append((a, b))
            key = ZH_SYNONYMS[name]
            before = text[max(0, a - 2):a]
            if any(before.endswith(n) for n in ZH_NEGATIONS):
                out.setdefault(key, 0)
                continue
            num = re.match(r"\s*(?:[:：]|是|有|大概|约)?\s*(\d{1,2})(?:\s*/\s*10|分)?", text[b:])
            val = int(num.group(1)) if num and int(num.group(1)) <= 10 else None
            if out.get(key) is None:
                out[key] = val
    sleep = None
    m = re.search(r"睡了?\s*(?:大概|约|只)?\s*(\d+(?:\.\d+)?|[一两二三四五六七八九十])\s*个?\s*(半)?\s*(?:小时|h)",
                  text)
    if m and _zh_num(m.group(1)) is not None:
        sleep = _zh_num(m.group(1)) + (0.5 if m.group(2) else 0)
    return out, sleep


EXTRACTION_PROMPT = """You convert a person's free-text daily health log into JSON.
Return ONLY a JSON object with keys:
  symptoms: object mapping symptom name (lowercase, e.g. fatigue, brain_fog, headache, pain, nausea, dizziness) to severity 0-10.
            Map words: mild=3, moderate=5, bad=7, severe=8, terrible=9; "no X" = 0. Only include symptoms mentioned.
  unrated: list of symptom names that were mentioned without any score or intensity word (give them severity 4)
  period_started: true only if the person says their period started today
  nothing_unusual: true if they say there was nothing to report
  Symptoms may be written in Chinese (e.g. 腰酸背痛 = back_pain, 舌头长泡 = mouth_ulcer, 胃疼 = stomach_pain).
  sleep_hours: number or null
  exertion: integer 0-10 or null (bed all day=1, short walk=4, busy day/run/lots of walking=7, hike/gym/moving=8;
            steps: <3k=1, 3-6k=3, 6-10k=5, 10-15k=7, >=15k=9)
  foods: list of foods/drinks mentioned (lowercase)
  meds: list of medications/supplements taken (lowercase)
  notes: the original text, trimmed
Do not infer anything that is not stated. Do not add diagnoses."""


def llm_extract(text: str, llm: LLMClient, extra_symptoms: tuple[str, ...] = ()) -> tuple[ExtractedEntry, dict]:
    prompt = EXTRACTION_PROMPT
    if extra_symptoms:
        prompt += "\nThis person also tracks these symptoms by name: " + ", ".join(extra_symptoms) + ".\n"
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
    meta = {"attempts": 0, "errors": []}
    for _ in range(2):
        meta["attempts"] += 1
        resp = llm.complete(messages, tools=None, json_mode=True)
        raw = resp.content or ""
        try:
            raw_json = re.search(r"\{.*\}", raw, re.S)
            return ExtractedEntry.model_validate(json.loads(raw_json.group(0) if raw_json else raw)), meta
        except (ValidationError, json.JSONDecodeError, AttributeError) as e:
            meta["errors"].append(str(e)[:300])
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That did not validate: {str(e)[:300]}. Return corrected JSON only."},
            ]
    # fall back to the deterministic parser rather than failing the user's log
    meta["fallback"] = "rule_based"
    return rule_extract(text, extra_symptoms), meta


def extract_entry(text: str, date: dt.date, llm: LLMClient, extra_symptoms: tuple[str, ...] = ()) -> tuple[Entry, dict]:
    extra_symptoms = tuple(extra_symptoms)
    if isinstance(llm, MockLLM):
        ex, meta = rule_extract(text, extra_symptoms), {"backend": "rule_based"}
    else:
        ex, meta = llm_extract(text, llm, extra_symptoms)
        meta["backend"] = "llm"
    d = ex.model_dump()
    unrated = d.pop("unrated")
    meta["period_started"] = d.pop("period_started")
    meta["nothing_unusual"] = d.pop("nothing_unusual")
    entry = Entry(date=date, raw_text=text, **d, context={"unrated": unrated} if unrated else {})
    return entry, meta
