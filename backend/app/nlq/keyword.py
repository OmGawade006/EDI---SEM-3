"""Offline, deterministic keyword parser (SPEC 7.9). No network, no model.

Pipeline: lowercase -> split into tokens (commas/periods/semicolons/colons are kept as clause breaks, other
punctuation is dropped) -> simple plural stripping -> greedy longest-phrase match against the dictionaries below.
Every content word that no rule consumed (and that is not a stopword) is returned in ``unmatched_terms``.

Negation: a negation phrase ("no", "without", "except", "not", "far from", ...) negates the class mentions that
follow it up to a clause break or a boundary word (with, near, in, during, ...). "and"/"or"/"nor" do NOT end the
scope, so "forest without urban and water" excludes both urban and water. A negated season means "all other seasons".
"""

from __future__ import annotations

import re

from app.nlq.gazetteer import ALIASES, region_for
from app.nlq.schema import SEASONS, QueryPlan

FOREST = ("Broad-leaved forest", "Coniferous forest", "Mixed forest")

# class -> trigger phrases (singular, lowercase). Matching is done on stemmed tokens, so plurals are covered.
CLASS_SYNONYMS: dict[str, tuple[str, ...]] = {
    "Arable land": (
        "crop", "cropland", "crop land", "farmland", "farm land", "field", "agriculture", "agricultural", "farming",
        "farm", "arable", "wheat", "cereal", "maize", "corn", "rice", "paddy", "plowed", "ploughed",
    ),
    "Permanent crops": (
        "vineyard", "orchard", "olive", "olive grove", "grove", "vine", "fruit tree", "plantation", "berry",
        "permanent crop",
    ),
    "Pastures": ("pasture", "meadow", "grazing", "hayfield", "paddock", "grazing land"),
    "Complex cultivation patterns": ("complex cultivation", "cultivation pattern", "patchwork"),
    "Land principally occupied by agriculture, with significant areas of natural vegetation": (
        "agriculture with natural vegetation", "farmland with natural vegetation",
    ),
    "Agro-forestry areas": ("agroforestry", "agro forestry", "dehesa"),
    "Natural grassland and sparsely vegetated areas": (
        "grassland", "grass land", "grass", "steppe", "savanna", "sparsely vegetated", "sparse vegetation",
        "bare rock", "rocky",
    ),
    "Moors, heathland and sclerophyllous vegetation": (
        "heath", "heathland", "moor", "moorland", "sclerophyllous", "maquis",
    ),
    "Transitional woodland, shrub": (
        "shrub", "shrubland", "scrub", "scrubland", "bush", "transitional woodland", "clear cut", "clearcut",
    ),
    "Beaches, dunes, sands": ("beach", "dune", "sand", "sandy", "sand dune"),
    "Inland wetlands": ("wetland", "marsh", "bog", "peat", "peatbog", "swamp", "fen", "mire", "inland wetland"),
    "Coastal wetlands": (
        "salt marsh", "saltmarsh", "saline", "salt pan", "intertidal", "tidal flat", "mudflat", "coastal wetland",
    ),
    "Inland waters": (
        "river", "lake", "reservoir", "stream", "pond", "water", "waterbody", "water body", "canal", "creek",
        "water course", "watercourse", "inland water", "waterway",
    ),
    "Marine waters": (
        "sea", "coast", "coastal", "ocean", "marine", "lagoon", "estuary", "coastline", "seaside", "bay", "gulf",
        "marine water",
    ),
    "Urban fabric": (
        "town", "city", "urban", "building", "village", "settlement", "residential", "housing", "suburb",
        "built up", "house", "urban fabric",
    ),
    "Industrial or commercial units": (
        "industrial", "industry", "factory", "port", "harbour", "harbor", "commercial", "warehouse",
    ),
}
# generic forest words -> all three forest classes unless a qualifier is present in the same polarity
FOREST_WORDS = ("forest", "forested", "wood", "woodland", "woods")
FOREST_QUALIFIERS: dict[str, str] = {
    "conifer": "Coniferous forest", "coniferous": "Coniferous forest", "pine": "Coniferous forest",
    "spruce": "Coniferous forest", "evergreen": "Coniferous forest",
    "broadleaf": "Broad-leaved forest", "broad leaved": "Broad-leaved forest", "broadleaved": "Broad-leaved forest",
    "deciduous": "Broad-leaved forest", "oak": "Broad-leaved forest", "beech": "Broad-leaved forest",
    "mixed forest": "Mixed forest", "mixed wood": "Mixed forest", "mixed woodland": "Mixed forest",
}
MODALITY_WORDS: dict[str, str] = {
    "sar": "s1", "radar": "s1", "sentinel 1": "s1", "s1": "s1", "backscatter": "s1",
    "optical": "s2", "rgb": "s2", "sentinel 2": "s2", "s2": "s2", "colour": "s2", "color": "s2",
    "multispectral": "s2",
}
SEASON_WORDS: dict[str, str] = {
    "winter": "winter", "spring": "spring", "summer": "summer", "autumn": "autumn",
    "december": "winter", "january": "winter", "february": "winter",
    "march": "spring", "april": "spring",
    "june": "summer", "july": "summer", "august": "summer",
    "september": "autumn", "october": "autumn", "november": "autumn",
}
# ordinary English words that are also season/month names: only a season after one of these words
AMBIGUOUS_SEASONS: dict[str, str] = {"fall": "autumn", "may": "spring"}
AMBIGUOUS_PREV = frozenset({"in", "during", "the", "of", "early", "late", "mid", "not", "without", "except"})
# a scope breaker right after a negation phrase ("not in summer") does not end the negation
NEG_GRACE = frozenset({"in", "during", "on", "at", "over", "across", "within"})
NEGATION_PHRASES = (
    "not near", "not close to", "far from", "away from", "other than", "but not", "free of", "no", "not",
    "without", "except", "excluding", "exclude", "avoid", "avoiding", "minus", "nor",
)
# words that end a negation scope (and/or/nor deliberately do not)
SCOPE_BREAKERS = frozenset({
    "with", "near", "in", "during", "over", "across", "around", "by", "next", "close", "beside", "along", "on",
    "at", "within", "from", "for", "show", "find", "using", "that", "which", "where", "but",
})
STOPWORDS = frozenset("""
a an the of in on at to for from by with and or nor but near next close around over across along beside within
show find me give get search look looking display list want need please can could would i we you it its is are was
were be been being has have had that this these those which where who what some any all each every other more most
mostly only just also very much many lots lot little big large small bigger containing contain contains covered
covering cover covers area areas region zone patch patches tile tiles image images picture pictures photo photos
imagery scene scenes data satellite result results example examples match matches like similar same land place
places location locations part parts mainly dominated dominant full of top first best using use
""".split())
BOUNDARY_PUNCT = {",", ".", ";", ":", "!", "?"}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*|[,.;:!?]")
_PATCH_ID_RE = re.compile(
    r"\b(?:S2[AB]_MSIL2A_\d{8}T\d{6}_\d+_\d+|S1[AB]_IW_GRDH_1SDV_\d{8}T\d{6}_[0-9A-Z]+_\d+_\d+)\b", re.IGNORECASE)
_TOPK_RES = (
    re.compile(r"\b(?:top|first|best)\s+(\d{1,4})\b"),
    re.compile(r"\b(\d{1,4})\s+(?:results?|patch(?:es)?|images?|scenes?|tiles?|examples?|matches)\b"),
)


def stem(word: str) -> str:
    """Very simple plural stripping (also applied to the dictionary phrases)."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _tokenize(text: str) -> list[tuple[str, str]]:
    """(stemmed, original) pairs. Hyphens split words ("sentinel-1" == "sentinel 1"); punctuation clause breaks stay."""
    out: list[tuple[str, str]] = []
    for t in _TOKEN_RE.findall(text.lower()):
        if t in BOUNDARY_PUNCT:
            out.append((t, t))
        else:
            out.extend((stem(p), p) for p in t.split("-"))
    return out


def _phrase_table() -> dict[tuple[str, ...], tuple[str, str]]:
    """stemmed phrase tuple -> (kind, value). Longest phrase wins at match time."""
    table: dict[tuple[str, ...], tuple[str, str]] = {}

    def add(phrase: str, kind: str, value: str) -> None:
        table[tuple(stem(w) for w in phrase.split())] = (kind, value)

    for cls, phrases in CLASS_SYNONYMS.items():
        for p in phrases:
            add(p, "class", cls)
    for p in FOREST_WORDS:
        add(p, "forest", "*")
    for p, cls in FOREST_QUALIFIERS.items():
        add(p, "forest_q", cls)
    for p, m in MODALITY_WORDS.items():
        add(p, "modality", m)
    for p, s in SEASON_WORDS.items():
        add(p, "season", s)
    for p, c in ALIASES.items():
        add(p, "country", c)
    for p in NEGATION_PHRASES:
        add(p, "neg", "")
    return table


_TABLE = _phrase_table()
_MAX_PHRASE = max(len(k) for k in _TABLE)


def _dedupe(seq: list[str]) -> list[str]:
    return list(dict.fromkeys(seq))


def _mask_top_k(text: str) -> tuple[int | None, str]:
    """Extract 'top N' / 'N results'; returns (N, text with the matched span blanked)."""
    low = text.lower()
    for rx in _TOPK_RES:
        m = rx.search(low)
        if m:
            return int(m.group(1)), low[: m.start()] + " " + low[m.end():]
    return None, low


def _summary(plan: QueryPlan) -> str:
    mod = {"s1": "Sentinel-1 (SAR)", "s2": "Sentinel-2 (optical)", None: "Sentinel-2 (optical, default)"}[plan.target_modality]
    parts: list[str] = []
    if plan.similar_to_patch_id:
        parts.append(f"similar to {plan.similar_to_patch_id}")
    if plan.include_classes:
        parts.append("with " + ", ".join(plan.include_classes))
    if plan.exclude_classes:
        parts.append("excluding " + ", ".join(plan.exclude_classes))
    if plan.season:
        parts.append("in " + "/".join(plan.season))
    if plan.region:
        parts.append(f"in {plan.region.name}")
    parts.append(f"top {plan.top_k}")
    return f"{mod} patches " + ", ".join(parts)


def parse_keywords(text: str) -> QueryPlan:
    """Parse free text into a validated QueryPlan (parser='keyword')."""
    patch_ids = _PATCH_ID_RE.findall(text)
    work = _PATCH_ID_RE.sub(" ", text)
    top_k_raw, work = _mask_top_k(work)
    toks = _tokenize(work)

    include: list[str] = []
    exclude: list[str] = []
    seasons_pos: list[str] = []
    seasons_neg: list[str] = []
    modalities: list[str] = []
    countries: list[str] = []
    unmatched: list[str] = []
    # forest handling, per polarity (False=include, True=exclude): generic forest word vs explicit qualifiers
    forest: dict[bool, dict] = {False: {"generic": False, "q": []}, True: {"generic": False, "q": []}}

    neg = False
    grace = False
    i, n = 0, len(toks)
    while i < n:
        t, orig = toks[i]
        if t in BOUNDARY_PUNCT:
            neg = grace = False
            i += 1
            continue
        hit: tuple[int, tuple[str, str]] | None = None
        for ln in range(min(_MAX_PHRASE, n - i), 0, -1):
            key = tuple(x[0] for x in toks[i: i + ln])
            if any(k in BOUNDARY_PUNCT for k in key):
                continue
            if key in _TABLE:
                hit = (ln, _TABLE[key])
                break
        if hit is None:
            prev = toks[i - 1][0] if i > 0 else ""
            if t in AMBIGUOUS_SEASONS and prev in AMBIGUOUS_PREV:
                (seasons_neg if neg else seasons_pos).append(AMBIGUOUS_SEASONS[t])
            elif t in SCOPE_BREAKERS:
                if not (grace and t in NEG_GRACE):
                    neg = False
            elif t not in STOPWORDS and t not in AMBIGUOUS_SEASONS:
                unmatched.append(orig)
            grace = False
            i += 1
            continue
        ln, (kind, value) = hit
        grace = False
        if kind == "neg":
            neg, grace = True, True
        elif kind == "class":
            (exclude if neg else include).append(value)
        elif kind == "forest":
            forest[neg]["generic"] = True
        elif kind == "forest_q":
            forest[neg]["q"].append(value)
        elif kind == "modality":
            modalities.append(value)
        elif kind == "season":
            (seasons_neg if neg else seasons_pos).append(value)
        elif kind == "country":
            countries.append(value)
        i += ln

    for polarity, target in ((False, include), (True, exclude)):
        f = forest[polarity]
        if f["q"]:
            target.extend(f["q"])
        elif f["generic"]:
            target.extend(FOREST)

    include, exclude = _dedupe(include), _dedupe(exclude)
    include = [c for c in include if c not in exclude]  # an explicit negation wins

    season = [s for s in SEASONS if s in set(seasons_pos)]
    if seasons_neg:
        banned = set(seasons_neg)
        season = [s for s in (season or SEASONS) if s not in banned]

    mods = _dedupe(modalities)
    target = mods[0] if len(mods) == 1 else None
    if len(mods) > 1:
        unmatched.append("(conflicting modality words ignored)")

    country_names = _dedupe(countries)
    region = region_for(country_names[0]) if country_names else None
    if len(country_names) > 1:
        unmatched.extend(c.lower() for c in country_names[1:])
        unmatched.append("(only one region is supported)")

    top_k = 10 if top_k_raw is None else max(1, min(50, top_k_raw))

    plan = QueryPlan(
        target_modality=target, include_classes=include, exclude_classes=exclude, season=season, region=region,
        top_k=top_k, similar_to_patch_id=patch_ids[0] if patch_ids else None,
        unmatched_terms=_dedupe(unmatched), parser="keyword", summary="",
    )
    return plan.model_copy(update={"summary": _summary(plan)})
