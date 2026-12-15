"""One fixed hardware class shared by serving and all research jobs in a run."""

GPU_KINDS = {
    "a100-40gb": {
        "label": "A100 40GB",
        "lsf_model": "NVIDIAA100_SXM4_40GB",
        "family": "A100",
        "min_mb": 38000,
        "max_mb": 43000,
    },
    "a100-80gb": {
        "label": "A100 80GB",
        "lsf_model": "NVIDIAA100_SXM4_80GB",
        "family": "A100",
        "min_mb": 76000,
        "max_mb": 84000,
    },
    "h100-80gb": {
        "label": "H100 80GB",
        "lsf_model": "NVIDIAH10080GBHBM3",
        "family": "H100",
        "min_mb": 76000,
        "max_mb": 84000,
    },
}


def gpu_kind(value):
    kind = {"40GB": "a100-40gb", "80GB": "a100-80gb"}.get(value, value)
    if kind not in GPU_KINDS:
        raise ValueError(f"Unknown GPU kind: {value}")
    return kind


def validate_gpu(info, kind):
    target = GPU_KINDS[gpu_kind(kind)]
    if (
        target["family"] not in info.get("name", "")
        or not target["min_mb"] <= info.get("memory_total_mb", 0) <= target["max_mb"]
    ):
        raise RuntimeError(
            f"This run requires {target['label']} on production A, B, and every research worker; got {info.get('name', 'unknown')}"
        )


def gpu_request(kind, count):
    kind = gpu_kind(kind)
    # Explicit per-host counts remain independent of LSF CPU task slots.
    # vLLM's 80% device budget needs real free memory, not just a GPU ID.
    memory = 34 if kind == "a100-40gb" else 68
    return f"num={count}/host:mode=exclusive_process:gmodel={GPU_KINDS[kind]['lsf_model']}:gmem={memory}G"
