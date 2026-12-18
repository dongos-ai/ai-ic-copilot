"""Audit a structured memo against its cited evidence using the standard library."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext

from .topics import MEMO_QUERIES


@dataclass
class EvidenceItem:
    id: str           # "E1".. passages, "F1".. financial facts, "R1".. red flags
    kind: str         # "passage" | "financial" | "red_flag"
    source: str
    section: str
    short_label: str  # e.g. "10-K Item 1A", "Call Q&A", "XBRL Revenue", "Valuation", "Red-flag check"
    text: str


@dataclass
class EvidencePack:
    items: list[EvidenceItem]
    section_ids: dict[str, list[str]] = field(default_factory=dict)

    def get(self, id: str) -> EvidenceItem | None:
        return next((item for item in self.items if item.id == id), None)

    @property
    def ids(self) -> set[str]:
        return {item.id for item in self.items}

    def to_prompt(self) -> str:
        """The evidence as the models see it: financial facts, red flags, then document passages."""
        groups = [("financial", "## Financial data (SEC XBRL)"), ("red_flag", "## Red-flag checks"),
                  ("passage", "## Document passages")]
        parts = []
        for kind, heading in groups:
            parts.append(heading)
            items = [item for item in self.items if item.kind == kind]
            if not items:
                parts.append("(none)")
            for item in items:
                text = _as_data(item.text)
                if kind == "passage":
                    parts.append(f"[{item.id}] {item.short_label} — {item.source}, {item.section}\n{text}")
                elif kind == "red_flag":
                    parts.append(f"[{item.id}] {text} (Source: {item.source})")
                else:
                    parts.append(f"[{item.id}] {text}")
        topics = [f"- {MEMO_QUERIES.get(key, {}).get('title', key)}: {', '.join(ids)}"
                  for key, ids in self.section_ids.items() if ids]
        if topics:
            parts.append("## Passages by memo topic\n" + "\n".join(topics))
        return "\n\n".join(parts)


_FAKE_ID_RE = re.compile(r"(?im)^[ \t]*\[([EFR]\d+)\]")
_PROMPT_TAG_RE = re.compile(r"</?\s*(?:evidence_pack|analyst_reports)\s*>", re.IGNORECASE)


def _as_data(text: str) -> str:
    """Document text made inert: it cannot close the prompt's tags or start a fake "[F1]" evidence line."""
    return _PROMPT_TAG_RE.sub("", _FAKE_ID_RE.sub(r"(\1)", text))


@dataclass
class CitationAudit:
    claims_total: int = 0
    claims_kept: int = 0
    dropped: list[str] = field(default_factory=list)
    invalid_ids: list[str] = field(default_factory=list)
    quotes_verified: int = 0
    quotes_removed: int = 0


CLAIM_KEYS = ("thesis", "business_overview", "bull_case", "bear_case", "top_risks", "red_flags", "questions",
              "points", "risks", "red_flag_review")
SEVERITY_KEYS = ("top_risks", "risks")
DECISIONS = ("Buy", "Hold", "Pass")
CONVICTIONS = ("Low", "Medium", "High")
SEVERITIES = ("High", "Medium", "Low")
VERDICTS = ("Consistent", "Mixed", "Contradicted")
NEGATIONS = ("not", "no", "never")  # "not a Buy" must not parse as Buy (nor "don't buy": any "...n't")

_ID_RE = re.compile(r"\b([EFR])\s*-?\s*(\d+)\b", re.IGNORECASE)  # "E3", "[e3]", "F 12", "R-2"
_INLINE_REF_RE = re.compile(r"\s*\[[EFR]\s*-?\s*\d+[^\]]*\]", re.IGNORECASE)  # "[E3 · 10-K Item 1A]" in prose
_POWERS = {"k": 3, "thousand": 3, "m": 6, "mm": 6, "million": 6,
           "b": 9, "bn": 9, "billion": 9, "t": 12, "trillion": 12}
_TABLE_UNIT_RE = re.compile(r"\bin\s+(thousand|million|billion|trillion)s\b", re.IGNORECASE)
# A dash between two numbers separates a range, as in "45-46%" or "2024-2025".
_NUMBER_RE = re.compile(
    r"(?P<prefix>(?<![\d%])[-+−]\$?|\$[-+−]?)?"
    r"(?P<number>\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
    # A single trailing percent marker applies to both ends of a range.
    r"(?P<percent>\s*(?:%|percent\b)|(?=\s*(?:[-–—]|to\b)\s*[-+−]?\d+(?:\.\d+)?\s*(?:%|percent\b)))?"
    # NBSP is common in filings. Limit hyphenated scales to full words to avoid 10-K.
    r"(?:[^\S\r\n]*(?:-(?=thousand|million|billion|trillion))?(?P<scale>thousand|million|billion|trillion|mm|bn|[kmbt])\b)?",
    re.IGNORECASE,
)
# Document references are not figures: "10-K", "Item 1A", "Note 19", "Q4", evidence ids such as "F15".
_DOC_REF_RE = re.compile(r"\b(?:10-[KQ]|8-K|Item\s+\d+[A-C]?|Note\s+\d+|Q[1-4]|[EFR]\d+)", re.IGNORECASE)
_QUOTE_CHARS = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',  # curly quotes
                              "\u2013": "-", "\u2014": "-", "\u00a0": " "})  # dashes, no-break space


def enforce_citations(memo: dict, pack: EvidencePack) -> tuple[dict, CitationAudit]:
    """Drop claims that lack a valid evidence ID or state numbers their evidence does not contain, blank
    quotes that are not verbatim, and normalize the vote.

    Works on the Chair memo and on analyst outputs. Pure and defensive: never raises on malformed output.
    """
    audit = CitationAudit()
    if not isinstance(memo, dict):
        return {}, audit
    out = dict(memo)
    for key in CLAIM_KEYS:
        if key in out:
            out[key] = _clean_claims(out[key], pack, audit, "risk" if key in SEVERITY_KEYS else "claim")
    if "said_vs_shows" in out:
        out["said_vs_shows"] = _clean_claims(out["said_vs_shows"], pack, audit, "said_vs_shows")
    if "vote" in out:
        out["vote"] = _clean_vote(out["vote"], pack, audit)
    return out, audit


def _clean_claims(value, pack: EvidencePack, audit: CitationAudit, kind: str = "claim") -> list[dict]:
    """The claims that cite valid ids their content agrees with; the rest are logged in audit.dropped.

    kind: "claim", "risk" (adds a severity), "said_vs_shows" (a two-sided row) or "trigger" (what would change
    the call; it may name a new threshold, so its numbers are not checked).
    """
    kept = []
    for raw in _as_list(value):
        claim = _coerce_claim(raw, kind)
        if claim is None:
            continue
        audit.claims_total += 1
        claim["citations"] = _valid_ids(claim["citations"], pack, audit)
        if not claim["citations"]:
            audit.dropped.append(f"{_claim_text(claim)} (no valid citation)")
            continue
        problem = _evidence_problem(claim, kind, pack)
        if problem:
            audit.dropped.append(f"{_claim_text(claim)} ({problem})")
            continue
        if claim["quote"]:
            if _quote_matches(claim["quote"], claim["citations"], pack):
                audit.quotes_verified += 1
            else:
                claim["quote"] = ""
                audit.quotes_removed += 1
        audit.claims_kept += 1
        kept.append(claim)
    return kept


def _coerce_claim(raw, kind: str) -> dict | None:
    """Rebuild one claim with the expected keys and types; None if it has no text.

    Citation tags typed into the prose ("grew 6.4% [F2]") move into "citations", where they are checked.
    """
    if isinstance(raw, str):
        raw = {"text": raw}
    if not isinstance(raw, dict):
        return None
    if kind == "said_vs_shows":
        claim = {"management_said": _as_text(raw.get("management_said")),
                 "numbers_show": _as_text(raw.get("numbers_show")),
                 "verdict": _pick(raw.get("verdict"), VERDICTS, "Unclear")}
        text_keys = ("management_said", "numbers_show")
    else:
        claim = {"text": _as_text(raw.get("text") or raw.get("claim"))}
        text_keys = ("text",)
        if kind == "risk":
            claim["severity"] = _pick(raw.get("severity"), SEVERITIES, "Unrated")
    citations = _as_list(raw.get("citations"))
    for key in text_keys:
        citations += _INLINE_REF_RE.findall(claim[key])
        claim[key] = _INLINE_REF_RE.sub("", claim[key]).strip()
    if not any(claim[key] for key in text_keys):
        return None
    claim["citations"] = citations
    claim["quote"] = _as_text(raw.get("quote")).strip("\"' \u201c\u201d\u2018\u2019")
    return claim


def _claim_text(claim: dict) -> str:
    return " / ".join(claim[key] for key in ("text", "management_said", "numbers_show") if claim.get(key))


def _valid_ids(values: list, pack: EvidencePack, audit: CitationAudit) -> list[str]:
    """Normalize cited ids ("[e3]" -> "E3"), keep those in the pack (deduped, in order), log the rest."""
    valid = pack.ids
    ids: list[str] = []
    for raw in values:
        if isinstance(raw, dict):
            raw = raw.get("id")
        text = _as_text(raw)
        # IDs are labels. Avoid Python's integer digit limit on malformed model output.
        found = []
        for letter, digits in _ID_RE.findall(text):
            number = "".join(str(unicodedata.decimal(d)) for d in digits)
            found.append(letter.upper() + (number.lstrip("0") or "0"))
        if text and not found:
            audit.invalid_ids.append(text)
        for cid in found:
            if cid not in valid:
                audit.invalid_ids.append(cid)
            elif cid not in ids:
                ids.append(cid)
    return ids


def _evidence_problem(claim: dict, kind: str, pack: EvidencePack) -> str:
    """Why a cited claim is still not backed by its citations ("" when it is)."""
    if kind == "said_vs_shows" and not {"E", "F"} <= {cid[0] for cid in claim["citations"]}:
        return "needs both an E and an F citation"
    if kind != "trigger":
        missing = _unsupported_numbers(_claim_text(claim), claim["citations"], pack)
        if missing:
            return "numbers not in the cited evidence: " + ", ".join(missing)
    return ""


@dataclass(frozen=True)
class _Figure:
    number: str
    value: Decimal  # normalized to base units before rounding
    power: int
    percent: bool
    marked: bool

    def matches(self, source: Decimal) -> bool:
        if source == self.value:
            return True
        # A tiny positive quantity should not justify a reported zero or a loss.
        if not source or not self.value or source.is_signed() != self.value.is_signed():
            return False
        # "$416.2 billion" has a reporting increment of 10**8 base units.
        places = len(self.number.partition(".")[2])
        increment = Decimal(f"1e{self.power - places}")
        with localcontext() as context:
            context.prec = max(context.prec, len(self.number) + 1)
            try:
                return source.quantize(increment, rounding=ROUND_HALF_EVEN) == self.value
            except InvalidOperation:  # unrelated source exceeds the claim's precision
                return False


def _numbers(text: str):
    """Parse signed amounts exactly, including the abbreviations used by format_money."""
    for match in _NUMBER_RE.finditer(text):
        prefix = match["prefix"] or ""
        sign = "-" if "-" in prefix or "−" in prefix else ""
        number = sign + match["number"]
        percent = match["percent"] is not None
        power = 0 if percent else _POWERS.get((match["scale"] or "").lower(), 0)
        value = Decimal(f"{number.replace(',', '')}e{power}")
        yield _Figure(number, value, power, percent, bool(prefix or power))


def _source_values(text: str):
    """Respect an explicit table heading when a grouped amount has no suffix."""
    heading = None
    for line in text.splitlines():
        unit = _TABLE_UNIT_RE.search(line)
        if unit:
            heading = _POWERS[unit.group(1).lower()]
        elif "|" not in line:
            heading = None
        for figure in _numbers(line):
            if "|" in line and not figure.percent and not figure.power and "," in figure.number:
                # Preserve the historical fallback only for pipe-delimited rows that
                # lost their heading. An explicit heading rules out both assumptions.
                mantissa = figure.number.replace(",", "")
                if heading is not None:
                    yield False, Decimal(f"{mantissa}e{heading}")
                    continue
                yield False, Decimal(mantissa + "e6")
            yield figure.percent, figure.value


def _unsupported_numbers(text: str, ids: list[str], pack: EvidencePack) -> list[str]:
    """Compare like units at the precision of the claim. This cannot verify meaning."""
    values = {True: set(), False: set()}
    for cid in ids:
        for percent, value in _source_values(pack.get(cid).text):
            values[percent].add(value)
    missing = []
    for figure in _numbers(_DOC_REF_RE.sub(" ", text)):
        if not figure.marked and not figure.percent and "." not in figure.number and figure.value < 10:
            continue  # bare counts such as "3 segments"
        if figure.number not in missing and not any(figure.matches(v) for v in values[figure.percent]):
            missing.append(figure.number)
    return missing


def _normalize_for_match(text: str) -> str:
    return " ".join(text.translate(_QUOTE_CHARS).lower().split())


def _quote_matches(quote: str, ids: list[str], pack: EvidencePack) -> bool:
    """True if the quote appears verbatim (ignoring case, whitespace, curly quotes) in a cited E passage."""
    needle = _normalize_for_match(quote).rstrip(".,;: ")
    if not needle:
        return False
    return any(needle in _normalize_for_match(pack.get(cid).text) for cid in ids if cid.startswith("E"))


def _clean_vote(vote, pack: EvidencePack, audit: CitationAudit) -> dict:
    if not isinstance(vote, dict):
        vote = {"decision": vote}
    decision = _pick(vote.get("decision"), DECISIONS, "No vote")
    return {
        "decision": decision,
        "conviction": "n/a" if decision == "No vote" else _pick(vote.get("conviction"), CONVICTIONS, "n/a"),
        "rationale": _clean_claims(vote.get("rationale"), pack, audit),
        "what_would_change": _clean_claims(vote.get("what_would_change"), pack, audit, "trigger"),
    }


def _pick(value, options: tuple[str, ...], default: str) -> str:
    """First word of `value` that names an option ("strong buy" -> "Buy", "Medium-High" -> "Medium").

    A negation before it ("not a Buy", "do not buy") gives the default.
    """
    lookup = {option.lower(): option for option in options}
    for word in re.findall(r"[a-z]+(?:'t)?", _as_text(value).lower().translate(_QUOTE_CHARS)):
        if word in NEGATIONS or word.endswith("n't"):
            return default
        if word in lookup:
            return lookup[word]
    return default


def _as_text(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return ""


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]
