"""Symptom vocabulary grouped by body system, in English and Chinese.

Scattered, occasional symptoms are the point: a sore back one week, a tongue blister the next, a stomach
ache a month later. Grouping them by body system lets the notebook (and a clinician) see when several
systems keep getting involved. Pure data: no imports from the rest of the package.
"""
from __future__ import annotations

# canonical key -> (body system, English label, English synonyms, Chinese synonyms)
SYMPTOMS: dict[str, tuple[str, str, tuple[str, ...], tuple[str, ...]]] = {
    "back_pain": ("musculoskeletal", "back pain",
                  ("back pain", "backache", "back ache", "lower back pain", "sore back", "back hurts"),
                  ("腰酸背痛", "腰酸", "腰痛", "腰疼", "背痛", "背疼")),
    "joint_pain": ("musculoskeletal", "joint pain",
                   ("joint pain", "joint pains", "sore joints", "achy joints", "aching joints"),
                   ("关节痛", "关节疼", "关节酸痛")),
    "pain": ("musculoskeletal", "body pain",
             ("pain", "body aches", "aches", "muscle pain", "muscle aches"),
             ("浑身疼", "全身酸痛", "肌肉痛", "肌肉酸痛")),
    "mouth_ulcer": ("oral", "mouth ulcer",
                    ("mouth ulcer", "mouth ulcers", "canker sore", "canker sores", "tongue blister", "blister on my tongue",
                     "tongue blisters", "mouth sore", "mouth sores", "ulcer on my tongue"),
                    ("舌头长泡", "舌头起泡", "舌头上长泡", "嘴里长泡", "口腔溃疡", "口疮", "嘴巴溃疡")),
    "cheilitis": ("oral", "cheilitis (lip inflammation)",
                  ("cheilitis", "cracked lips", "chapped lips", "lip inflammation", "sore lips", "angular cheilitis"),
                  ("唇炎", "嘴唇干裂", "嘴角裂", "嘴唇脱皮", "烂嘴角")),
    "stomach_pain": ("digestive", "stomach pain",
                     ("stomach pain", "stomach ache", "stomachache", "tummy ache", "abdominal pain", "stomach hurts"),
                     ("胃疼", "胃痛", "肚子疼", "肚子痛", "腹痛", "胃不舒服")),
    "bloating": ("digestive", "bloating", ("bloating", "bloated"), ("腹胀", "胀气", "肚子胀")),
    "nausea": ("digestive", "nausea", ("nausea", "nauseous", "queasy"), ("恶心", "想吐")),
    "diarrhea": ("digestive", "diarrhea", ("diarrhea", "diarrhoea", "loose stools"), ("腹泻", "拉肚子")),
    "constipation": ("digestive", "constipation", ("constipation", "constipated"), ("便秘",)),
    "period_pain": ("reproductive", "period pain",
                    ("period pain", "period cramps", "menstrual cramps", "cramps", "painful period"),
                    ("痛经", "经期疼", "来例假肚子疼")),
    "pelvic_pain": ("reproductive", "pelvic pain",
                    ("pelvic pain", "lower abdominal pain", "lower belly pain"),
                    ("盆腔痛", "小腹痛", "小腹疼", "下腹痛", "下腹疼")),
    "heavy_period": ("reproductive", "heavy period", ("heavy period", "heavy bleeding", "heavy flow"),
                     ("经量大", "月经量多", "例假量大")),
    "spotting": ("reproductive", "spotting", ("spotting",), ("点滴出血", "少量出血")),
    "headache": ("neurological", "headache", ("headache", "migraine", "head pain"), ("头痛", "头疼", "偏头痛")),
    "dizziness": ("neurological", "dizziness", ("dizziness", "dizzy", "lightheaded"), ("头晕", "头昏")),
    "brain_fog": ("neurological", "brain fog", ("brain fog", "fog", "foggy"), ("脑雾", "脑子不清楚")),
    "fatigue": ("energy", "fatigue",
                ("fatigue", "tired", "tiredness", "exhaustion", "exhausted", "energy crash"),
                ("疲劳", "很累", "乏力", "没力气", "疲惫")),
    "poor_sleep": ("sleep", "poor sleep",
                   ("poor sleep", "slept badly", "slept poorly", "insomnia", "bad sleep", "couldn't sleep"),
                   ("失眠", "睡不好", "睡眠差", "睡得不好")),
    "eczema": ("skin", "eczema flare",
               ("eczema", "eczema flare", "atopic dermatitis", "dermatitis", "dermatitis flare", "skin flare",
                "flare on my skin", "inflamed skin", "red patches"),
               ("特应性皮炎", "异位性皮炎", "湿疹", "皮炎", "皮炎发作", "湿疹发作", "皮肤发炎", "红斑")),
    "itchy_skin": ("skin", "itchy skin",
                   ("itchy skin", "itching", "itchy", "itch", "scratching", "scratched"),
                   ("皮肤痒", "瘙痒", "好痒", "很痒", "发痒", "痒")),
    "dry_skin": ("skin", "dry skin", ("dry skin", "flaky skin", "skin peeling", "cracked skin"),
                 ("皮肤干", "皮肤干燥", "皮肤脱皮", "皮肤裂")),
    "rash": ("skin", "rash", ("rash", "hives", "skin rash"), ("皮疹", "起疹子", "荨麻疹", "起红疹")),
    "hair_loss": ("skin", "hair loss", ("hair loss", "losing hair"), ("脱发", "掉头发")),
    "dry_eyes": ("eyes", "dry eyes", ("dry eyes", "dry eye"), ("眼睛干", "眼干")),
    "low_fever": ("general", "low fever", ("low fever", "low-grade fever", "feverish"), ("低烧", "发低烧")),
    "night_sweats": ("general", "night sweats", ("night sweats",), ("盗汗", "夜里出汗")),
    "anxiety": ("mood", "anxiety", ("anxiety", "anxious"), ("焦虑",)),
    "low_mood": ("mood", "low mood", ("low mood", "feeling down", "feeling low"), ("情绪低落", "心情低落")),
}

SYSTEM_LABELS = {
    "musculoskeletal": "Muscles & joints", "oral": "Mouth & lips", "digestive": "Digestive",
    "reproductive": "Menstrual & pelvic", "neurological": "Head & nerves", "energy": "Energy",
    "sleep": "Sleep", "skin": "Skin & hair", "eyes": "Eyes", "general": "General", "mood": "Mood", "other": "Other",
}

# Phrases meaning "my period started today" (logged as a cycle start, not as a symptom).
PERIOD_START = ("period started", "got my period", "period came", "period today", "started my period",
                "来例假", "例假来了", "来月经", "月经来了", "大姨妈来了", "来大姨妈")
NOTHING_UNUSUAL = ("nothing unusual", "no symptoms", "feeling fine", "felt fine", "all good",
                   "没什么异常", "没有不舒服", "一切正常", "挺好的")

EN_SYNONYMS = {s: k for k, (_, _, en, _) in SYMPTOMS.items() for s in en}
ZH_SYNONYMS = {s: k for k, (_, _, _, zh) in SYMPTOMS.items() for s in zh}
ZH_NEGATIONS = ("没有", "没", "不")


def system_of(symptom: str) -> str:
    return SYMPTOMS[symptom][0] if symptom in SYMPTOMS else "other"


def label_of(symptom: str) -> str:
    return SYMPTOMS[symptom][1] if symptom in SYMPTOMS else symptom.replace("_", " ")
