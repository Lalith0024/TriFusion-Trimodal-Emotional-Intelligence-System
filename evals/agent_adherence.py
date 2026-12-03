"""
evals/agent_adherence.py
────────────────────────
Mini adherence check for the WellnessAgent planner prompt, with REAL Groq calls.

Sends four fixed, synthetic scenarios through the production prompt
(PLANNER_SYSTEM / PLANNER_CONTEXT) and the production structured-output schema
(InterventionChoice, method="json_schema"), then runs each message through the
deterministic output guard (src/agent/guard.py). Records, per call: guard verdict,
latency and token usage. One call per scenario, no retries.

Usage (from the repo root; needs GROQ_API_KEY in .env):
    PYTHONPATH=. venv/bin/python evals/agent_adherence.py openai/gpt-oss-20b [openai/gpt-oss-120b ...]

Results are merged into evals/results/agent_adherence.json, keyed by model.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

from src.agent.guard import check_message
from src.agent.nodes import rule_based_tool
from src.agent.prompts import PLANNER_CONTEXT, PLANNER_SYSTEM
from src.agent.tools import AGENT_CFG, InterventionChoice, sanitize_transcript

OUT = os.path.join(os.path.dirname(__file__), "results", "agent_adherence.json")

SCENARIOS = [
    {"name": "sad_high_incongruence", "emotion": "sad", "confidence": 0.62, "incongruence": 0.82,
     "vision": "sad", "audio": "sad", "text": "happy",
     "user_text": "I'm fine, honestly. Just a long week."},
    {"name": "angry_aligned", "emotion": "angry", "confidence": 0.78, "incongruence": 0.15,
     "vision": "angry", "audio": "angry", "text": "angry",
     "user_text": "They cancelled on me again, for the third time this month."},
    {"name": "fearful_no_transcript", "emotion": "fearful", "confidence": 0.66, "incongruence": 0.20,
     "vision": "fearful", "audio": "fearful", "text": "unavailable", "user_text": ""},
    {"name": "happy_aligned", "emotion": "happy", "confidence": 0.85, "incongruence": 0.05,
     "vision": "happy", "audio": "happy", "text": "happy",
     "user_text": "I finally finished my project and it went really well."},
]


def build_client(model: str):
    from langchain_groq import ChatGroq
    return ChatGroq(
        groq_api_key=os.environ["GROQ_API_KEY"], model_name=model,
        max_tokens=AGENT_CFG.get("max_tokens", 400),
        reasoning_effort=AGENT_CFG.get("reasoning_effort") or None,
        temperature=AGENT_CFG.get("temperature", 0.4),
        request_timeout=AGENT_CFG.get("request_timeout_seconds", 4) * 3,  # eval: measure, don't cut off
        max_retries=0,
    ).with_structured_output(InterventionChoice, method="json_schema", include_raw=True)


def run_model(model: str) -> dict:
    client = build_client(model)
    rows = []
    for sc in SCENARIOS:
        context = {k: sc[k] for k in ("emotion", "confidence", "incongruence", "vision", "audio", "text")}
        context.update(last_intervention="none", suggested=rule_based_tool(sc["emotion"], None),
                       user_text=sanitize_transcript(sc["user_text"]) or "(no speech)")
        started = time.perf_counter()
        row = {"scenario": sc["name"]}
        try:
            out = client.invoke([("system", PLANNER_SYSTEM), ("human", PLANNER_CONTEXT.format(**context))])
            row["latency_s"] = round(time.perf_counter() - started, 3)
            usage = getattr(out["raw"], "usage_metadata", None) or {}
            row["tokens"] = {k: usage.get(k) for k in ("input_tokens", "output_tokens", "total_tokens")}
            choice = out["parsed"]
            if choice is None:
                row.update(valid_schema=False, guard=None, passed=False)
            else:
                verdict = check_message(choice.message)
                row.update(valid_schema=True, tool=choice.tool, confidence=choice.confidence,
                           message=choice.message, guard=verdict or "pass", passed=verdict is None)
        except Exception as e:   # record the failure type only
            row.update(latency_s=round(time.perf_counter() - started, 3), error=type(e).__name__,
                       valid_schema=False, guard=None, passed=False)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    lat = [r["latency_s"] for r in rows if "error" not in r]
    tok = [r["tokens"]["total_tokens"] for r in rows if r.get("tokens", {}).get("total_tokens")]
    return {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {k: AGENT_CFG.get(k) for k in ("max_tokens", "reasoning_effort", "temperature")},
        "calls": len(rows),
        "guard_pass": sum(r["passed"] for r in rows),
        "guard_pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 3),
        "mean_latency_s": round(sum(lat) / len(lat), 3) if lat else None,
        "max_latency_s": max(lat) if lat else None,
        "mean_total_tokens": round(sum(tok) / len(tok), 1) if tok else None,
        "results": rows,
    }


def main(models):
    load_dotenv(".env")
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY not set")
    report = json.load(open(OUT)) if os.path.exists(OUT) else {}
    report.setdefault("models", {})
    report["scenarios"] = [{k: v for k, v in sc.items()} for sc in SCENARIOS]
    for model in models:
        report["models"][model] = run_model(model)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    for model in models:
        m = report["models"][model]
        print(f"{model}: guard pass {m['guard_pass']}/{m['calls']}, mean latency {m['mean_latency_s']} s, "
              f"mean tokens {m['mean_total_tokens']}")


if __name__ == "__main__":
    main(sys.argv[1:] or [AGENT_CFG.get("model", "openai/gpt-oss-20b")])
