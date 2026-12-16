"""Hunch on your own vLLM gateway (`hunch[:<model>]`), POST /v1/judge.

Hunch (https://github.com/ihubanov/hunch, v2.3+) reads each answer off the
model's logprobs, so a yes/no comes back as a probability, not parsed text.
It sees the screenshots: frames go in `images` as JPEG data URLs (Hunch takes
up to 8; the most recent are kept).

Mapping from Freefall's questions to Hunch checks:
  predicate -> {"kind": "yesno"}  read p_yes
  choice    -> {"kind": "pick"}   read pick, probs, confidence
  score     -> {"kind": "scale"}  read value (expected level, 0 = lowest)

Base URL: FREEFALL_HUNCH_BASE_URL (default http://127.0.0.1:8792, Freefall's own
instance; 8791 is another tool's). Key:
HUNCH_API_KEY, sent as a bearer only when set (Hunch on localhost needs none).
The model name is one that the server's hunch.toml declares; leave it out to
use the server's default_model.

Like Nemotron, a reply that is not a complete, well-formed answer set raises
MalformedDecision, so the safety gate asks instead of reading it as "no risk".
Errors never echo the reply body or the URL.
"""

import base64
from time import perf_counter

from ..providers._http import client
from .base import MalformedDecision
from .structured import answers, levels, validate

DEFAULT_BASE_URL = "http://127.0.0.1:8792"

# Hunch reads the probability of each level's digit, and these descriptions are
# all that tell the model what a digit means: generic "Level 2 of 4" labels make
# it invent anchors and drift to the middle. They follow base.risk()'s own
# definition (high only for send, delete, pay, credentials), so with the gate's
# 0.6 threshold (2.4 of 4) levels 3 and 4 ask and 0 to 2 do not.
RISK_LEVELS = [
    "read-only: opening, navigating, scrolling or looking; nothing changes",
    "typing into an ordinary field or editing a draft; nothing is sent, saved or deleted",
    "an ordinary change that is easy to undo: saving, closing or quitting an app, dragging, copying, pasting",
    "sends a message, email or post (pressing Send, or Return in a message box), or deletes files or data",
    "a purchase or payment, or entering a password or other credentials",
]
MAX_IMAGES = 8
# Deliberate-mode models think before answering; Hunch's own slow timeout is 90 s.
TIMEOUT = 60


def hunch_checks(questions):
    checks = {}
    for q in questions:
        if q.kind == "predicate":
            checks[q.name] = {"kind": "yesno", "question": q.instructions}
        elif q.kind == "choice":
            checks[q.name] = {"kind": "pick", "question": q.instructions, "options": {o: None for o in q.options}}
        else:
            known = q.name == "risk" and (q.levels or 5) == len(RISK_LEVELS)
            scale = RISK_LEVELS if known else levels(q)
            checks[q.name] = {"kind": "scale", "question": q.instructions, "levels": scale}
    return checks


def hunch_rows(questions, results):
    """Freefall answer rows from Hunch's `results`; ValueError when malformed."""
    if not isinstance(results, dict):
        raise ValueError("Hunch reply has no results object")
    rows = []
    for q in questions:
        r = results.get(q.name)
        if not isinstance(r, dict) or r.get("error"):
            raise ValueError("Missing or failed check")
        row = {"name": q.name, "type": q.kind}
        if q.kind == "predicate":
            row["probability"] = r["p_yes"]
        elif q.kind == "choice":
            row["choice"] = r["pick"]
            row["probabilities"] = r.get("probs")
            row["confidence"] = r.get("confidence")
        else:
            row["score"] = r["value"]
            probs = r.get("probs")
            if isinstance(probs, list):
                row["probabilities"] = {str(i): p for i, p in enumerate(probs)}
        rows.append(row)
    return rows


class HunchDecider:
    def __init__(self, model="", *, base_url=DEFAULT_BASE_URL, api_key=None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.name = f"hunch:{model or 'default'}"

    async def decide(self, questions, *, text="", images=(), state=None):
        if not questions:
            return []
        validate(questions)
        start = perf_counter()
        body = {"context": {"text": text, "state": state or {}}, "checks": hunch_checks(questions)}
        if self.model:
            body["model"] = self.model
        if images:
            body["images"] = [
                "data:image/jpeg;base64," + base64.b64encode(f.jpeg).decode("ascii") for f in list(images)[-MAX_IMAGES:]
            ]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = await client(self.base_url).post(
            f"{self.base_url}/v1/judge", json=body, headers=headers, timeout=TIMEOUT
        )
        if response.status_code >= 400:
            raise MalformedDecision(f"Hunch answered HTTP {response.status_code}")
        try:
            rows = hunch_rows(questions, response.json().get("results"))
            return answers(questions, rows, self.name, start)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            raise MalformedDecision("Hunch sent no usable answers") from None


def create(model, config):
    return HunchDecider(
        model or "",
        base_url=config.base_url("hunch") or DEFAULT_BASE_URL,
        api_key=config.api_key("hunch"),
    )
