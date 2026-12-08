"""Insight wording: an LLM rephrases rule results; it never invents numbers (spec).

* The request carries only rule ids, facts (numbers) and a draft sentence per insight, with
  players as slot labels (A1, B2). Names are substituted locally afterwards, so no personal
  data leaves the machine.
* Every number in the model's text must appear in that insight's facts; otherwise that
  insight falls back to its template sentence.
* No credentials, no `anthropic` package, `insights.use_llm: false`, an API error or a
  refusal: every insight falls back to its template.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from footvision.analytics.insights.base import InsightResult
from footvision.config import InsightsConfig

log = logging.getLogger(__name__)

SLOT_RE = re.compile(r"\b[AB][12]\b")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
LANGUAGE = {"he": "Hebrew", "en": "English"}

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "insights": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["id", "title", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["insights"],
    "additionalProperties": False,
}

SYSTEM = (
    "You write the insights section of a footvolley (2v2) match report for amateur and league "
    "players. For each draft insight, write a short title (at most 6 words) and one or two "
    "clear, encouraging coaching sentences in {language}. Keep the meaning of the draft. Use "
    "only numbers that appear in that insight's facts, written exactly as given; do not add "
    "numbers, statistics, causes or drills that the facts do not support. Refer to players "
    "only by their labels exactly as written (A1, A2, B1, B2), never by invented names. "
    "Return every insight id you were given, once."
)


@dataclass
class Worded:
    id: str
    rule_id: str
    subject: str
    title: str
    text: str
    source: str  # llm | template

    def to_json(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _numbers(text: str) -> set[str]:
    return {n.replace(",", ".") for n in NUMBER_RE.findall(SLOT_RE.sub(" ", text))}


def _fact_numbers(facts: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for v in facts.values():
        if isinstance(v, bool):
            continue
        if isinstance(v, int | float):
            out.add(f"{v:g}")
            out.add(str(v))
            if float(v).is_integer():
                out.add(str(int(v)))
    return out


def numbers_ok(text: str, facts: dict[str, Any]) -> bool:
    return _numbers(text) <= _fact_numbers(facts)


def substitute_names(text: str, names: dict[str, str]) -> str:
    return SLOT_RE.sub(lambda m: names.get(m.group(0), m.group(0)), text)


def _labels() -> dict[str, str]:
    return {s: s for s in ("A1", "A2", "B1", "B2")}


def template_wording(r: InsightResult, idx: int, lang: str, names: dict[str, str]) -> Worded:
    title = {"he": TITLES_HE, "en": TITLES_EN}[lang].get(r.rule_id, r.rule_id)
    return Worded(f"i{idx}", r.rule_id, r.subject, title, r.text(lang, names), "template")


TITLES_HE = {
    "coverage_gap": "חור בכיסוי",
    "reception_quality": "איכות הקבלה",
    "serve_efficiency": "יעילות ההגשה",
    "defensive_position": "עמדת הגנה",
    "attack_landing": "פיזור ההתקפות",
}
TITLES_EN = {
    "coverage_gap": "Coverage gap",
    "reception_quality": "Reception quality",
    "serve_efficiency": "Serve efficiency",
    "defensive_position": "Defensive position",
    "attack_landing": "Attack placement",
}


class RefusalError(RuntimeError):
    pass


def _fail(
    fallback: list[Worded], meta: dict[str, Any], why: str
) -> tuple[list[Worded], dict[str, Any]]:
    log.warning("insight wording falls back to templates: %s", why)
    meta["error"] = why[:300]
    return fallback, meta


def _call_llm(results: list[InsightResult], cfg: InsightsConfig) -> dict[str, dict[str, str]]:
    """{id: {title, text}} from Claude, or raises."""
    import anthropic

    payload = [
        {
            "id": f"i{i}",
            "rule": r.rule_id,
            "subject": r.subject,
            "facts": r.facts,
            "draft": r.text(cfg.language, _labels()),
        }
        for i, r in enumerate(results)
    ]
    # Plain dicts typed as Any: the SDK's TypedDict params do not accept dict literals
    # built outside the call.
    output_config: Any = {
        "effort": cfg.llm_effort,
        "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
    }
    messages: Any = [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=cfg.llm_model,
        max_tokens=4000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config=output_config,
        system=SYSTEM.format(language=LANGUAGE[cfg.language]),
        messages=messages,
    )
    if response.stop_reason == "refusal":
        raise RefusalError
    text = "".join(b.text for b in response.content if b.type == "text")
    data = json.loads(text)
    return {d["id"]: {"title": d["title"], "text": d["text"]} for d in data["insights"]}


def word_insights(
    results: list[InsightResult], cfg: InsightsConfig, names: dict[str, str]
) -> tuple[list[Worded], dict[str, Any]]:
    """Wording for each selected result, and a small provenance record."""
    fallback = [template_wording(r, i, cfg.language, names) for i, r in enumerate(results)]
    meta: dict[str, Any] = {"model": None, "llm_used": 0, "error": None}
    if not cfg.use_llm or not results:
        return fallback, meta
    try:
        import anthropic
    except ImportError:
        meta["error"] = "anthropic package not installed (uv sync --extra llm)"
        return fallback, meta
    try:
        llm = _call_llm(results, cfg)
    except anthropic.AuthenticationError:
        return _fail(fallback, meta, "no valid credentials (ant auth login or ANTHROPIC_API_KEY)")
    except anthropic.RateLimitError:
        return _fail(fallback, meta, "rate limited after retries")
    except anthropic.APIStatusError as exc:
        return _fail(fallback, meta, f"API error {exc.status_code}")
    except anthropic.APIConnectionError:
        return _fail(fallback, meta, "network error")
    except anthropic.AnthropicError as exc:  # e.g. no credentials configured at all
        return _fail(fallback, meta, f"client error: {exc}")
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        return _fail(fallback, meta, f"malformed model output: {exc}")
    except RefusalError:
        return _fail(fallback, meta, "model declined the request")
    meta["model"] = cfg.llm_model
    out: list[Worded] = []
    for i, r in enumerate(results):
        got = llm.get(f"i{i}")
        if got is None or not numbers_ok(got["text"], r.facts):
            out.append(fallback[i])
            continue
        meta["llm_used"] += 1
        out.append(
            Worded(
                f"i{i}",
                r.rule_id,
                r.subject,
                substitute_names(got["title"], names),
                substitute_names(got["text"], names),
                "llm",
            )
        )
    return out, meta
