"""A fixed A/A recovery protocol; never retry until a favorable window appears."""

from __future__ import annotations

from .metrics import comparison


def assess_baseline(pairs, policy, *, confirmation=False):
    ordered = sorted(pairs, key=lambda p: p["a"]["start"])
    windows = {"full": comparison(ordered, policy)}
    if confirmation:
        middle = len(ordered) // 2
        windows.update(
            first_half=comparison(ordered[:middle], policy),
            second_half=comparison(ordered[middle:], policy),
        )
    reasons = []
    for name, metrics in windows.items():
        if (
            metrics["a"]["errors"]
            or metrics["b"]["errors"]
            or metrics["gain"] is None
            or metrics["paired"] != metrics["a"]["count"]
        ):
            reasons.append(f"{name}: missing or invalid baseline observations")
        elif abs(metrics["gain"]) > policy.aa_max_difference:
            reasons.append(
                f"{name}: {abs(metrics['gain']):.1%} p95 TPOT difference exceeds {policy.aa_max_difference:.0%}"
            )
    if confirmation and any(
        windows["full"]["strata"].get(s, 0) < policy.min_stratum
        for s in ("short_unique", "long_unique", "short_shared", "long_shared")
    ):
        reasons.append("Confirmation lacks coverage in every workload stratum")
    return {
        "decision": "investigate" if reasons else "pass",
        "reasons": reasons or ["Baseline consistency checks passed"],
        "metrics": windows["full"],
        "windows": windows,
    }
