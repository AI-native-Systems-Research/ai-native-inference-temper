import dataclasses

from canary_vllm.config import Policy
from canary_vllm.metrics import Observation, evaluate, summary


def pairs(count=256, gain=0.30):
    result = []
    strata = ["short_unique", "long_unique", "short_shared", "long_shared"]
    for i in range(count):
        a = Observation(
            str(i), strata[i % 4], i, end=i + 1.1, first=i + 0.1, last=i + 1.09, output_tokens=100
        ).as_dict()
        b = Observation(
            str(i),
            strata[i % 4],
            i,
            end=i + 0.1 + 0.99 * (1 - gain) + 0.01,
            first=i + 0.1,
            last=i + 0.1 + 0.99 * (1 - gain),
            output_tokens=100,
        ).as_dict()
        result.append({"a": a, "b": b})
    return result


def test_tpot_uses_usage_tokens_not_stream_chunk_count():
    o = Observation("id", "short_unique", 10, first=11, last=15, end=16, output_tokens=9)
    assert o.tpot == 0.5
    assert o.ttft == 1


def test_single_token_tpot_undefined_and_failure_still_counted():
    o = Observation("id", "short_unique", 0, first=1, last=1, end=2, output_tokens=1)
    assert o.tpot is None
    samples = [o.as_dict(), Observation("bad", "short_unique", 0, end=3, error="timeout").as_dict()]
    m = summary(samples)
    assert m["count"] == 2 and m["errors"] == 1 and m["p95_tpot_ms"] is None


def test_significant_gain_passes_frozen_gate():
    p = dataclasses.replace(Policy(), bootstrap_draws=100)
    gate = evaluate(pairs(), 130, p, initial=True)
    assert gate["decision"] == "expand"
    assert gate["metrics"]["gain_lower"] > 0.29


def test_insufficient_data_cannot_pass():
    assert evaluate(pairs(8), 130, Policy(), initial=True)["decision"] == "hold"


def test_short_duration_cannot_pass():
    assert evaluate(pairs(), 1, Policy(), initial=True)["decision"] == "hold"


def test_errors_fail_even_when_remaining_requests_are_fast():
    data = pairs()
    data[0]["b"]["error"] = "incomplete stream"
    assert evaluate(data, 130, Policy(), initial=True)["decision"] == "abort"


def test_ttft_regression_fails():
    data = pairs()
    for p in data:
        p["b"]["ttft"] = 0.5
    assert (
        evaluate(data, 130, dataclasses.replace(Policy(), bootstrap_draws=100), initial=True)[
            "decision"
        ]
        == "abort"
    )


def test_undefined_telemetry_does_not_pass():
    data = pairs()
    data[0]["b"]["tpot"] = None
    assert evaluate(data, 130, Policy(), initial=True)["decision"] == "hold"


def test_no_gain_is_not_a_win():
    p = dataclasses.replace(Policy(), bootstrap_draws=100)
    assert evaluate(pairs(gain=0), 130, p, initial=True)["decision"] == "hold"


def test_missing_workload_stratum_holds():
    data = pairs()
    for p in data:
        p["a"]["stratum"] = "short_unique"
    assert (
        evaluate(data, 130, dataclasses.replace(Policy(), bootstrap_draws=100), initial=True)[
            "decision"
        ]
        == "hold"
    )


def test_e2e_tps_includes_prefill_and_queue_latency():
    sample = Observation("id", "short_unique", 0, first=2, last=3, end=4, output_tokens=8).as_dict()
    assert summary([sample])["e2e_tps"] == 2
    assert 1 / sample["tpot"] == 7


def test_nonfinite_measurement_cannot_pass():
    data = pairs()
    data[0]["b"]["latency"] = float("nan")
    assert evaluate(data, 130, Policy(), initial=True)["decision"] == "abort"


def test_observation_budget_covers_calibrated_low_rate():
    from canary_vllm.config import Policy

    policy = Policy()
    assert policy.observation_timeout(0.2, initial=True) > 256 / 0.2 + policy.request_timeout
    assert policy.observation_timeout(0.8, initial=True) >= max(
        policy.stage_timeout, 256 / 0.8 + policy.request_timeout
    )
    assert policy.min_pairs == 256 and policy.stage_pairs == 128


def rejected_pair():
    sample = Observation("rejected", "coding", 0, end=1, error="HTTP 400").as_dict()
    sample.update(upstream_status=400, upstream_error={"code": "context_length_exceeded"})
    return {"a": dict(sample), "b": dict(sample)}


def test_shared_input_rejection_preserves_raw_errors_and_required_valid_pairs():
    policy = dataclasses.replace(Policy(), min_pairs=16, min_stratum=2, bootstrap_draws=100)
    gate = evaluate([*pairs(16), rejected_pair()], 130, policy, initial=True)
    assert gate["decision"] == "expand"
    assert gate["metrics"]["a"]["errors"] == gate["metrics"]["b"]["errors"] == 1
    assert gate["metrics"]["a"]["engine_errors"] == 0
    assert gate["metrics"]["eligible_pairs"] == 16
    assert gate["metrics"]["excluded_context_pairs"] == 1
    assert evaluate([*pairs(15), rejected_pair()], 130, policy, initial=True)["decision"] == "hold"


def test_candidate_only_or_unrecognized_rejections_still_abort():
    policy = dataclasses.replace(Policy(), min_pairs=16, bootstrap_draws=100)
    rejected = rejected_pair()
    rejected["a"] = pairs(1)[0]["a"]
    assert evaluate([*pairs(16), rejected], 130, policy, initial=True)["decision"] == "abort"
    rejected = rejected_pair()
    rejected["a"]["upstream_status"] = 500
    assert evaluate([*pairs(16), rejected], 130, policy, initial=True)["decision"] == "abort"
