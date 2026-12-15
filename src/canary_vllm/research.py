from __future__ import annotations

import asyncio
import dataclasses
import time
from pathlib import Path

from .artifacts import atomic_json, read_json
from .benchmark import correctness, replay, warmup
from .config import Policy, ServingConfig, make_release
from .interaction import rejected
from .metrics import summary
from .rounds import candidate_path, initial_baseline


def describe_config_mechanism(baseline: ServingConfig, candidate: ServingConfig) -> str:
    mechanisms = []
    if baseline.eager and not candidate.eager:
        mechanisms.append(
            "Removing --enforce-eager allows vLLM to capture compatible GPU operations in CUDA graphs. "
            "Later decode steps replay the captured launch sequence, reducing CPU dispatch and kernel-launch overhead between GPU operations."
        )
    if candidate.max_num_seqs != baseline.max_num_seqs:
        mechanisms.append(
            f"Changing max_num_seqs from {baseline.max_num_seqs} to {candidate.max_num_seqs} changes how many active requests "
            "the scheduler can include in a batch. Larger batches share each iteration's execution overhead across more requests."
        )
    if candidate.max_num_batched_tokens != baseline.max_num_batched_tokens:
        mechanisms.append(
            f"Changing max_num_batched_tokens from {baseline.max_num_batched_tokens} to {candidate.max_num_batched_tokens} "
            "changes the token budget per scheduler iteration. A larger budget lets chunked prefill process more prompt tokens "
            "alongside decode work, completing long prompts in fewer scheduling passes."
        )
    if not baseline.prefix_cache and candidate.prefix_cache:
        mechanisms.append(
            "Prefix caching retains attention key/value blocks computed for earlier prompts. A later request with the same "
            "token prefix reuses those blocks and computes only the remaining prompt, reducing repeated prefill work."
        )
    return " ".join(mechanisms) or "The serving configuration is unchanged."


class AdaptiveProposer:
    """A bounded feedback-driven search; no language model or hard-coded winner."""

    def __init__(self, excluded_directions=None):
        self.tested = set()
        self.excluded_directions = excluded_directions if excluded_directions is not None else set()

    def propose(self, best: ServingConfig, last_metrics: dict | None):
        alternatives = []
        if best.eager:
            alternatives.append(
                (
                    dataclasses.replace(best, eager=False),
                    "Reduce decode overhead",
                    "Test graph execution while keeping batching and cache settings fixed.",
                )
            )
        if best.max_num_seqs < 32:
            alternatives.append(
                (
                    dataclasses.replace(best, max_num_seqs=best.max_num_seqs * 2),
                    "Increase scheduling capacity",
                    "Check whether admitting more concurrent sequences improves completed work without hurting latency.",
                )
            )
        if best.max_num_batched_tokens < 4096:
            alternatives.append(
                (
                    dataclasses.replace(
                        best, max_num_batched_tokens=best.max_num_batched_tokens * 2
                    ),
                    "Balance prefill and decode",
                    "Give prefill a larger token budget and measure the TTFT / TPOT tradeoff.",
                )
            )
        if not best.prefix_cache:
            alternatives.append(
                (
                    dataclasses.replace(best, prefix_cache=True),
                    "Reuse repeated prompt prefixes",
                    "Measure cache reuse on shared prefixes and check that unique-prefix traffic stays healthy.",
                )
            )
        if last_metrics and last_metrics.get("p95_ttft_ms", 0) > 1000:
            alternatives.sort(key=lambda item: item[1] != "Balance prefill and decode")
        for config, direction, hypothesis in alternatives:
            if config.id not in self.tested and direction not in self.excluded_directions:
                self.tested.add(config.id)
                return config, direction, hypothesis
        return None


async def research_loop(
    root: Path,
    engine,
    session,
    policy: Policy,
    provenance: dict,
    *,
    trials=6,
    simulate=False,
    continuous=False,
):
    current_round = None
    excluded_directions = set()
    proposer = None
    attempt = 0
    while True:
        context = read_json(root / "optimization.json", {})
        round_id = context.get("round", 1)
        baseline = context.get("baseline") or initial_baseline(root, provenance)
        if current_round != round_id:
            current_round, proposer, attempt = round_id, AdaptiveProposer(excluded_directions), 0
        attempt += 1
        candidate = await research_round(
            root,
            engine,
            session,
            policy,
            provenance,
            trials=trials,
            simulate=simulate,
            continuous=continuous,
            round_id=round_id,
            starting_baseline=baseline,
            proposer=proposer,
            attempt=attempt,
        )
        if not continuous:
            return
        while read_json(root / "optimization.json", {}).get("round", 1) == round_id:
            # Rejection does not advance the deployment round. Wait for the controller
            # to archive that manifest, then search from the unchanged baseline.
            if (
                candidate
                and rejected(root, candidate)
                and not candidate_path(root, round_id).exists()
            ):
                excluded_directions.add(candidate["direction"])
                break
            await asyncio.sleep(0.1)


async def research_round(
    root,
    engine,
    session,
    policy,
    provenance,
    *,
    trials,
    simulate,
    continuous,
    round_id,
    starting_baseline,
    proposer=None,
    attempt=1,
):
    state = {
        "mode": "adaptive tuner",
        "status": "starting",
        "direction": "Establish a baseline",
        "hypothesis": "Measure the conservative configuration before proposing changes.",
        "trials": [],
        "budget": trials,
        "started_at": time.time(),
        "gpu": {},
        "candidate": None,
    }

    def save():
        state["updated_at"] = time.time()
        atomic_json(root / "research.json", state)

    def status(**fields):
        state["gpu"].update(fields)
        save()

    engine.on_status = status
    proposer = proposer or AdaptiveProposer()
    evidence_dir = (
        root / "rounds" / f"{round_id:04d}" / "research" / f"attempt-{attempt:04d}"
        if continuous
        else root / "research"
    )
    baseline_config = ServingConfig(**starting_baseline["config"])
    best_config = baseline_config
    best_score = None
    baseline_checks = None
    candidate_published = False
    followups = 0

    async def measure(config, title, split, index):
        release = (
            starting_baseline if config == baseline_config else make_release(config, provenance)
        )
        state.update(
            status="loading",
            direction=title,
            current_config=config.as_dict(),
            current_release=release,
            trial_started_at=time.time(),
        )
        save()
        await engine.start(release)

        async def progress(value):
            state.update(status="warming", warmup={**value, "target": split})
            save()

        warmed = await warmup(
            session,
            engine.endpoint,
            seconds=policy.warmup_seconds,
            rps=policy.live_rps,
            tokens=policy.output_tokens,
            timeout=policy.request_timeout,
            on_progress=progress,
            split=f"{split}_warmup",
        )
        atomic_json(evidence_dir / f"{index}-{config.id}-{split}-warmup.json", warmed)
        if warmed["status"] == "failed":
            raise RuntimeError("Research warm-up contained failed requests")
        state["status"] = "measuring"
        state["gpu"]["status"] = "ready"
        save()
        checks = await correctness(session, engine.endpoint, timeout=policy.request_timeout)
        samples = await replay(
            session,
            engine.endpoint,
            count=16 if simulate else 48,
            rps=policy.live_rps,
            split=split,
            offset=index * 1000,
            tokens=policy.output_tokens,
            timeout=policy.request_timeout,
        )
        metrics = summary(samples)
        atomic_json(
            evidence_dir / f"{index}-{config.id}-{split}.json",
            {
                "release": release,
                "metrics": metrics,
                "samples": samples,
                "correctness": checks,
                "gpu": engine.info,
            },
        )
        return release, metrics, checks

    try:
        baseline_release, baseline_metrics, baseline_checks = await measure(
            baseline_config, "Establish a baseline", "baseline", 0
        )
        best_score = baseline_metrics["p95_tpot_ms"]
        if (
            baseline_metrics["errors"]
            or best_score is None
            or not any(c["pass"] for c in baseline_checks)
        ):
            raise RuntimeError(
                "Research baseline did not produce valid measurements/correctness smoke results"
            )
        state["trials"].append(
            {
                "index": 0,
                "direction": "Conservative baseline",
                "config": baseline_config.as_dict(),
                "release": baseline_release["id"],
                "metrics": baseline_metrics,
                "decision": "reference",
                "gain": 0,
            }
        )
        save()
        last_metrics = baseline_metrics
        for i in range(1, trials + 1):
            proposal = proposer.propose(best_config, last_metrics)
            if proposal is None:
                break
            config, direction, hypothesis = proposal
            state["hypothesis"] = hypothesis
            try:
                release, metrics, checks = await measure(config, direction, "discovery", i)
                valid = not metrics["errors"] and metrics["p95_tpot_ms"] is not None
                valid &= all(
                    not base["pass"] or new["pass"] for base, new in zip(baseline_checks, checks)
                )
                valid &= (
                    metrics["p95_ttft_ms"] is not None
                    and metrics["p95_ttft_ms"] <= policy.ttft_slo * 1000
                )
                gain = (
                    1 - metrics["p95_tpot_ms"] / baseline_metrics["p95_tpot_ms"] if valid else None
                )
                improve = valid and metrics["p95_tpot_ms"] < best_score
                if improve:
                    best_config, best_score = config, metrics["p95_tpot_ms"]
                item = {
                    "index": i,
                    "direction": direction,
                    "hypothesis": hypothesis,
                    "config": config.as_dict(),
                    "release": release["id"],
                    "metrics": metrics,
                    "gain": gain,
                    "decision": "promising" if improve else "rejected",
                    "reason": "Measured improvement"
                    if improve
                    else "No qualifying improvement over the best measured result",
                }
                state["trials"].append(item)
                last_metrics = metrics
                save()
                if not candidate_published and valid and gain >= policy.min_gain:
                    # Fresh held-out prompts, interleaved baseline / candidate measurements.
                    _, control, _ = await measure(
                        baseline_config,
                        "Confirm baseline on held-out traffic",
                        "validation",
                        100 + i,
                    )
                    confirmed_release, confirmed, confirmed_checks = await measure(
                        config, "Confirm candidate on held-out traffic", "validation", 100 + i
                    )
                    safe = not control["errors"] and not confirmed["errors"]
                    safe &= all(
                        not base["pass"] or new["pass"]
                        for base, new in zip(baseline_checks, confirmed_checks)
                    )
                    safe &= confirmed["p95_ttft_ms"] <= control["p95_ttft_ms"] * (
                        1 + policy.max_regression
                    )
                    safe &= confirmed["p95_e2e_ms"] <= control["p95_e2e_ms"] * (
                        1 + policy.max_regression
                    )
                    confirmed_gain = (
                        1 - confirmed["p95_tpot_ms"] / control["p95_tpot_ms"] if safe else 0
                    )
                    if safe and confirmed_gain >= policy.min_gain:
                        candidate = {
                            "run_id": root.name,
                            "round": round_id,
                            "mode": "simulated" if simulate else "live",
                            "release": confirmed_release,
                            "baseline": baseline_release,
                            "direction": direction,
                            "writeup": {
                                "title": direction + (" · simulated example" if simulate else ""),
                                "what_changed": "Change serving settings: "
                                + ", ".join(
                                    f"{key}: {baseline_config.as_dict()[key]} → {value}"
                                    for key, value in config.as_dict().items()
                                    if value != baseline_config.as_dict()[key]
                                ),
                                "why_it_worked": hypothesis,
                                "how_it_works": describe_config_mechanism(baseline_config, config),
                                "limitations": "Simulated responses and timing. No Gemma model, real coding agent, or SWE-bench score was evaluated."
                                if simulate
                                else "Limited synthetic workload and smoke correctness coverage.",
                            },
                            "confirmation": {
                                "baseline": control,
                                "candidate": confirmed,
                                "gain": confirmed_gain,
                                "e2e_tps_gain": confirmed["e2e_tps"] / control["e2e_tps"] - 1,
                            },
                            "created_at": time.time(),
                            "research_gpu": engine.info,
                        }
                        mailbox = candidate_path(root, round_id)
                        if mailbox.exists():
                            raise RuntimeError("Candidate already frozen; refusing replacement")
                        atomic_json(mailbox, candidate)
                        state["candidate"] = candidate
                        item["decision"] = "candidate frozen"
                        candidate_published = True
                        state["hypothesis"] = (
                            "The frozen candidate is being evaluated on production; subsequent trials belong to the next optimization."
                        )
                        save()
                        if continuous:
                            # Do not consume the remaining demo ideas while the user is
                            # reviewing. The next search starts on rejection or promotion.
                            state.update(
                                status="researching",
                                round=round_id,
                                direction="Candidate ready for review",
                                hypothesis="Approve to simulate the rollout, or reject to explore a different configuration.",
                            )
                            return candidate
                elif candidate_published:
                    followups += 1
                    if followups >= 2:
                        break
            except Exception as exc:
                state["trials"].append(
                    {
                        "index": i,
                        "direction": direction,
                        "config": config.as_dict(),
                        "decision": "failed",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
                save()
        state.update(
            status="complete" if candidate_published else "no_win",
            direction="Research budget complete"
            if candidate_published
            else "No qualifying candidate found",
            hypothesis="All trial results are preserved. No result was forced to pass.",
        )
        if continuous and candidate_published:
            state.update(status="researching", round=round_id, direction="Preparing the next round")
    except Exception as exc:
        state.update(
            status="failed",
            direction="Research needs attention",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        await engine.stop()
        save()
        if not continuous:
            atomic_json(
                root / "research-complete.json", {"status": state["status"], "time": time.time()}
            )
