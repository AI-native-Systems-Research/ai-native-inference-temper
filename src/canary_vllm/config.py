from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path

MODEL = "google/gemma-4-26B-A4B-it"
MODEL_LABEL = "Gemma 4 · 26B total / 4B active"
SNAPSHOT = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
# Live commands require an operator-owned snapshot; never assume another user's storage.
MODEL_PATH = os.environ.get("CANARY_MODEL_PATH")
CODEX_MODEL = "gpt-6-astra"


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()[:12]


@dataclasses.dataclass(frozen=True)
class ServingConfig:
    eager: bool = True
    max_num_seqs: int = 4
    max_num_batched_tokens: int = 512
    prefix_cache: bool = False
    gpu_memory_utilization: float = 0.8
    max_model_len: int = 16384

    def __post_init__(self):
        if self.max_num_seqs not in (4, 8, 16, 32):
            raise ValueError("max_num_seqs outside the allowed search space")
        if self.max_num_batched_tokens not in (512, 1024, 2048, 4096):
            raise ValueError("token budget outside the allowed search space")
        if self.gpu_memory_utilization != 0.8 or self.max_model_len != 16384:
            raise ValueError("Memory allocation and context are frozen for this experiment")

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)

    @property
    def id(self) -> str:
        return digest(self.as_dict())

    def flags(self) -> list[str]:
        flags = [
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            "1",
            "--max-model-len",
            str(self.max_model_len),
            "--max-num-seqs",
            str(self.max_num_seqs),
            "--max-num-batched-tokens",
            str(self.max_num_batched_tokens),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--enable-chunked-prefill",
            # Coding-agent traffic is text-only; skip multimodal encoder budgets.
            "--language-model-only",
            "--generation-config",
            "vllm",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "gemma4",
            "--reasoning-parser",
            "gemma4",
            "--enable-prefix-caching" if self.prefix_cache else "--no-enable-prefix-caching",
        ]
        if self.eager:
            flags += ["--enforce-eager"]
        return flags


@dataclasses.dataclass(frozen=True)
class Policy:
    min_pairs: int = 256
    stage_pairs: int = 128
    min_seconds: float = 120
    stage_seconds: float = 60
    min_stratum: int = 32
    min_gain: float = 0.10
    confidence_gain: float = 0.05
    max_regression: float = 0.10
    ttft_slo: float = 30.0
    tpot_slo: float = 0.10
    e2e_slo: float = 300.0
    request_timeout: float = 600
    traffic_mode: str = "opencode"
    stage_timeout: float = 900
    bootstrap_draws: int = 2000
    max_looks: int = 6
    live_rps: float = 0.8
    output_tokens: int = 96
    exposures: tuple[int, ...] = (1, 5, 25, 50, 100)
    aa_pairs: int = 48
    aa_max_difference: float = 0.10
    aa_warmup_pairs: int = 48
    warmup_seconds: float = 180
    aa_warmup_seconds: float = 300
    aa_confirmation_pairs: int = 256
    aa_confirmation_seconds: float = 300
    aa_hold_seconds: float = 1800

    def __post_init__(self):
        if self.traffic_mode not in ("opencode", "synthetic"):
            raise ValueError("Unknown traffic mode")
        if (
            not math.isfinite(self.live_rps)
            or self.live_rps <= 0
            or self.min_pairs < 4
            or self.stage_pairs < 4
        ):
            raise ValueError("Positive rate and sample sizes are required")
        if not 0 < self.confidence_gain <= self.min_gain < 1:
            raise ValueError("Invalid improvement thresholds")
        if self.output_tokens < 2 or self.output_tokens > 1024:
            raise ValueError("Output token budget must be between 2 and 1024")
        if (
            not self.exposures
            or any(
                not isinstance(step, int) or isinstance(step, bool) or not 1 <= step <= 100
                for step in self.exposures
            )
            or tuple(sorted(set(self.exposures))) != self.exposures
            or self.exposures[-1] != 100
        ):
            raise ValueError("Exposure steps must increase and end at 100")
        if min(self.aa_pairs, self.aa_warmup_pairs, self.aa_confirmation_pairs) < 8:
            raise ValueError("Baseline windows require at least 8 pairs")
        if (
            not 0 < self.aa_max_difference < 1
            or min(
                self.warmup_seconds,
                self.aa_warmup_seconds,
                self.aa_confirmation_seconds,
                self.aa_hold_seconds,
            )
            <= 0
        ):
            raise ValueError("Baseline tolerance and time budgets must be positive")

    def validate_live(self):
        if min(self.warmup_seconds, self.aa_warmup_seconds) < 180:
            raise ValueError("Live measurement phases require at least 180 seconds of warm-up")

    @classmethod
    def load(cls, path: str | None) -> Policy:
        data = json.loads(Path(path).read_text()) if path else {}
        if "exposures" in data:
            data["exposures"] = tuple(data["exposures"])
        return cls(**data)

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)

    def observation_timeout(self, live_rps: float, *, initial: bool) -> float:
        """Keep the same sample requirements after calibration reduces traffic."""
        if live_rps <= 0:
            raise ValueError("Observation rate must be positive")
        pairs = self.min_pairs if initial else self.stage_pairs
        minimum = self.min_seconds if initial else self.stage_seconds
        return max(self.stage_timeout, minimum, 1.2 * pairs / live_rps + self.request_timeout)


def cohort(user_id: str, experiment: str) -> int:
    return int(hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest()[:16], 16) % 10000


def make_release(config: ServingConfig, provenance: dict) -> dict:
    body = {"config": config.as_dict(), "model": MODEL, "snapshot": SNAPSHOT, **provenance}
    return {"id": digest(body), **body}
