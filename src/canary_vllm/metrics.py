from __future__ import annotations

import dataclasses
import math
from collections import Counter

import numpy as np

from .config import Policy


@dataclasses.dataclass
class Observation:
    request_id: str
    stratum: str
    start: float
    end: float = 0.0
    first: float | None = None
    last: float | None = None
    output_tokens: int = 0
    prompt_tokens: int = 0
    error: str | None = None
    text: str = ""
    dispatch_lag: float = 0.0

    @property
    def ttft(self):
        return self.first - self.start if self.first is not None else None

    @property
    def tpot(self):
        if self.first is None or self.last is None or self.output_tokens < 2:
            return None
        return (self.last - self.first) / (self.output_tokens - 1)

    def as_dict(self):
        return {
            **dataclasses.asdict(self),
            "ttft": self.ttft,
            "tpot": self.tpot,
            "latency": self.end - self.start,
        }


def quantile(values: list, q=0.95):
    return float(np.quantile(values, q)) if len(values) else None


def valid_timing(s):
    fields = ("start", "end", "latency", "ttft", "output_tokens")
    if any(
        not isinstance(s.get(k), (int, float)) or not math.isfinite(s[k]) or s[k] < 0
        for k in fields
    ):
        return False
    tpot = s.get("tpot")
    return (
        s["output_tokens"] > 0
        and s["latency"] > 0
        and (tpot is None or isinstance(tpot, (int, float)) and math.isfinite(tpot) and tpot >= 0)
    )


def context_rejection(sample):
    return bool(
        sample
        and sample.get("error")
        and sample.get("upstream_status") == 400
        and isinstance(sample.get("upstream_error"), dict)
        and sample["upstream_error"].get("code") == "context_length_exceeded"
        and sample.get("first") is None
        and sample.get("output_tokens") == 0
    )


def shared_context_rejection(pair):
    return context_rejection(pair.get("a")) and context_rejection(pair.get("b"))


def summary(samples: list[dict], duration: float | None = None) -> dict:
    invalid = [s for s in samples if not s.get("error") and not valid_timing(s)]
    good = [s for s in samples if not s.get("error") and valid_timing(s)]
    decode = [s for s in good if s.get("tpot") is not None]
    if duration is None and samples:
        timing = [s for s in samples if math.isfinite(s["end"]) and math.isfinite(s["start"])]
        duration = (
            max(s["end"] for s in timing) - min(s["start"] for s in timing) if timing else None
        )
    return {
        "count": len(samples),
        "successful": len(good),
        "errors": sum(bool(s.get("error")) for s in samples) + len(invalid),
        "p50_tpot_ms": quantile([s["tpot"] * 1000 for s in decode], 0.50),
        "p95_tpot_ms": quantile([s["tpot"] * 1000 for s in decode]),
        "p95_ttft_ms": quantile([s["ttft"] * 1000 for s in good]),
        "p95_e2e_ms": quantile([s["latency"] * 1000 for s in good]),
        "output_tps": sum(s["output_tokens"] for s in good) / duration
        if duration and duration > 0
        else None,
        "e2e_tps": sum(s["output_tokens"] for s in good) / sum(s["latency"] for s in good)
        if good and sum(s["latency"] for s in good) > 0
        else None,
        "completed_rps": len(good) / duration if duration and duration > 0 else None,
        "max_dispatch_lag_ms": max((s.get("dispatch_lag", 0) for s in samples), default=0) * 1000,
    }


def comparison(pairs: list[dict], policy: Policy, *, confidence=False) -> dict:
    a = summary([p["a"] for p in pairs])
    b = summary([p["b"] for p in pairs])
    rejected = sum(shared_context_rejection(p) for p in pairs)
    for metrics in (a, b):
        metrics["engine_errors"] = metrics["errors"] - rejected
    complete = [
        p
        for p in pairs
        if not p["a"].get("error")
        and not p["b"].get("error")
        and valid_timing(p["a"])
        and valid_timing(p["b"])
        and p["a"].get("tpot") is not None
        and p["b"].get("tpot") is not None
    ]
    result = {
        "a": a,
        "b": b,
        "paired": len(complete),
        "eligible_pairs": len(pairs) - rejected,
        "excluded_context_pairs": rejected,
        "strata": dict(Counter(p["a"]["stratum"] for p in complete)),
        "gain": None,
        "gain_lower": None,
        "gain_upper": None,
    }
    if not complete or not a["p95_tpot_ms"]:
        return result
    result["gain"] = 1 - b["p95_tpot_ms"] / a["p95_tpot_ms"]
    if confidence and len(complete) >= 8:
        # Paired moving-time-block bootstrap. Both sides use identical block draws.
        ordered = sorted(complete, key=lambda p: p["a"]["start"])
        block_len = max(4, int(np.sqrt(len(ordered))))
        blocks = [ordered[i : i + block_len] for i in range(0, len(ordered), block_len)]
        rng = np.random.default_rng(271828)
        gains = []
        for _ in range(policy.bootstrap_draws):
            draw = [p for idx in rng.integers(0, len(blocks), len(blocks)) for p in blocks[idx]]
            aq = np.quantile([p["a"]["tpot"] for p in draw], 0.95)
            bq = np.quantile([p["b"]["tpot"] for p in draw], 0.95)
            if aq > 0:
                gains.append(float(1 - bq / aq))
        alpha = 0.05 / policy.max_looks  # bounded decision points, familywise adjustment
        result.update(
            gain_lower=quantile(gains, alpha / 2),
            gain_upper=quantile(gains, 1 - alpha / 2),
            interval_method="paired time-block bootstrap; Bonferroni-adjusted",
            blocks=len(blocks),
        )
    return result


def evaluate(pairs: list[dict], elapsed: float, policy: Policy, *, initial: bool) -> dict:
    need = policy.min_pairs if initial else policy.stage_pairs
    seconds = policy.min_seconds if initial else policy.stage_seconds
    eligible = [p for p in pairs if not shared_context_rejection(p)]
    metrics = comparison(pairs, policy, confidence=len(eligible) >= need and elapsed >= seconds)
    reasons = []
    for side in ("a", "b"):
        m = metrics[side]
        if m["engine_errors"]:
            reasons.append(
                f"GPU {side.upper()} has {m['engine_errors']} failed or incomplete requests"
            )
        if m["p95_ttft_ms"] is not None and m["p95_ttft_ms"] > policy.ttft_slo * 1000:
            reasons.append(f"GPU {side.upper()} exceeds the TTFT limit")
        if m["p95_tpot_ms"] is not None and m["p95_tpot_ms"] > policy.tpot_slo * 1000:
            reasons.append(f"GPU {side.upper()} exceeds the TPOT limit")
    if reasons:
        return {"decision": "abort", "reasons": reasons, "metrics": metrics}
    if len(eligible) < need or elapsed < seconds or metrics["paired"] != len(eligible):
        return {
            "decision": "hold",
            "reasons": [f"Need {need} valid pairs and {seconds:g}s of observation"],
            "metrics": metrics,
        }
    if any(
        metrics["strata"].get(s, 0)
        < (policy.min_stratum if initial else max(4, policy.min_stratum // 2))
        for s in (
            ("coding",)
            if policy.traffic_mode == "opencode"
            and any(p["a"].get("stratum") == "coding" for p in eligible)
            else ("short_unique", "long_unique", "short_shared", "long_shared")
        )
    ):
        return {
            "decision": "hold",
            "reasons": ["Need more coverage in every workload stratum"],
            "metrics": metrics,
        }
    for name in ("p95_ttft_ms", "p95_e2e_ms"):
        if metrics["b"][name] > metrics["a"][name] * (1 + policy.max_regression):
            reasons.append(f"Candidate {name} regressed more than {policy.max_regression:.0%}")
    if metrics["b"]["p95_e2e_ms"] > policy.e2e_slo * 1000:
        reasons.append("Candidate exceeds end-to-end latency limit")
    if reasons:
        return {"decision": "abort", "reasons": reasons, "metrics": metrics}
    required = policy.confidence_gain if initial else -policy.max_regression
    if metrics["gain_lower"] is None or metrics["gain_lower"] < required:
        return {
            "decision": "hold",
            "reasons": ["The uncertainty interval does not yet satisfy the gate"],
            "metrics": metrics,
        }
    if initial and metrics["gain"] < policy.min_gain:
        return {
            "decision": "hold",
            "reasons": ["The candidate has not met the minimum meaningful gain"],
            "metrics": metrics,
        }
    return {
        "decision": "expand",
        "reasons": ["Measured improvement and latency/reliability guards pass"],
        "metrics": metrics,
    }
