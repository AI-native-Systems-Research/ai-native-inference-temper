import pytest

from canary_vllm.hardware import GPU_KINDS, validate_gpu


@pytest.mark.parametrize(
    "kind,name,mb",
    [
        ("a100-40gb", "NVIDIA A100-SXM4-40GB", 40960),
        ("a100-80gb", "NVIDIA A100-SXM4-80GB", 81920),
        ("h100-80gb", "NVIDIA H100 80GB HBM3", 81559),
    ],
)
def test_each_hardware_kind_accepts_only_its_own_family_and_memory(kind, name, mb):
    info = {"name": name, "memory_total_mb": mb}
    validate_gpu(info, kind)
    for other in GPU_KINDS:
        if other != kind:
            with pytest.raises(RuntimeError, match="This run requires"):
                validate_gpu(info, other)


def test_counts_are_per_host_and_memory_reservation_matches_device_size():
    from canary_vllm.hardware import gpu_request

    for kind in GPU_KINDS:
        for count in (1, 2):
            value = gpu_request(kind, count)
            assert f"num={count}/host" in value
            assert ("gmem=34G" if kind == "a100-40gb" else "gmem=68G") in value
