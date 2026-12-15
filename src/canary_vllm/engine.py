from __future__ import annotations

import asyncio
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import aiohttp

from .bundles import verified_bundle
from .config import MODEL_PATH, SNAPSHOT, ServingConfig, digest
from .hardware import validate_gpu


def runtime() -> dict:
    versions = {}
    for name in ("vllm", "torch", "transformers", "aiohttp"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return {"python": sys.version.split()[0], **versions}


def source_revision() -> str:
    if os.environ.get("CANARY_SOURCE_COMMIT"):
        return os.environ["CANARY_SOURCE_COMMIT"]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return revision + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unversioned"


def allocated_gpus(count: int) -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = [s.strip() for s in visible.split(",") if s.strip()]
    if len(devices) < count or any(s in ("-1", "none", "NoDevFiles") for s in devices):
        raise RuntimeError(
            f"Need {count} allocated GPUs in CUDA_VISIBLE_DEVICES, found {visible!r}; refusing to claim unallocated GPUs"
        )
    return devices[:count]


async def telemetry(device: str) -> dict:
    proc = await asyncio.create_subprocess_exec(
        "nvidia-smi",
        "-i",
        device,
        "--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu,temperature.gpu,driver_version",
        "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode:
        raise RuntimeError(stderr.decode()[:200])
    values = [s.strip() for s in stdout.decode().splitlines()[0].split(",")]
    return dict(
        uuid=values[0],
        name=values[1],
        memory_total_mb=float(values[2]),
        memory_used_mb=float(values[3]),
        utilization=float(values[4]),
        temperature=float(values[5]),
        driver=values[6],
        timestamp=time.time(),
    )


async def diagnostic_telemetry(device: str) -> dict:
    """Optional clock/power evidence. Missing driver fields must not stop serving."""
    proc = await asyncio.create_subprocess_exec(
        "nvidia-smi",
        "-i",
        device,
        "--query-gpu=pstate,clocks.current.sm,clocks.current.memory,power.draw,power.limit",
        "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=4)
    except BaseException:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
        raise
    if proc.returncode:
        raise RuntimeError(stderr.decode()[:200])
    values = [s.strip() for s in stdout.decode().splitlines()[0].split(",")]
    return dict(
        zip(("pstate", "sm_clock_mhz", "memory_clock_mhz", "power_w", "power_limit_w"), values)
    )


class Engine:
    def __init__(
        self,
        label: str,
        device: str,
        root: Path,
        session: aiohttp.ClientSession,
        on_status=None,
        model_path=MODEL_PATH,
    ):
        self.label, self.device, self.root, self.session = label, device, root, session
        self.on_status = on_status or (lambda **kw: None)
        self.model_path = model_path
        self.process = None
        self.release = None
        self.endpoint = ""
        self._log = None
        self.info = {}

    async def start(self, release: dict, *, timeout=900):
        if release.get("id") != digest({k: v for k, v in release.items() if k != "id"}):
            raise ValueError("Release manifest digest does not match its contents")
        await self.stop()
        self.on_status(status="loading", target_release=release, release=None)
        self.info = await telemetry(self.device)
        validate_gpu(self.info, release.get("gpu_kind", "a100-40gb"))
        validate_parsers()
        if release["runtime"]["vllm"] != runtime()["vllm"]:
            raise RuntimeError("Candidate/runtime vLLM version mismatch")
        config = (
            ServingConfig(**release["config"]) if release.get("launch_kind") != "bundle" else None
        )
        with socket.socket() as sock:
            sock.bind(("localhost", 0))
            port = sock.getsockname()[1]
        self.endpoint = f"http://localhost:{port}"
        cache = (
            Path(os.environ.get("CANARY_SCRATCH", "/tmp")) / f"canary-{self.root.name}-{self.label}"
        )
        cache.mkdir(parents=True, exist_ok=True)
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": self.device,
            "VLLM_NO_USAGE_STATS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_CACHE_ROOT": str(cache / "vllm"),
            "TRITON_CACHE_DIR": str(cache / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
            "CUDA_CACHE_PATH": str(cache / "cuda"),
        }
        log_dir = self.root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{self.label}-{release['id']}-{time.time_ns()}.log"
        self._log = log_path.open("w")
        if release.get("launch_kind") == "bundle":
            bundle = await asyncio.to_thread(verified_bundle, self.root, release["bundle_sha256"])
            env.update(
                CANARY_PYTHON=sys.executable,
                CANARY_MODEL_PATH=self.model_path,
                CANARY_SERVED_MODEL=release["model"],
                CANARY_PORT=str(port),
                CANARY_RELEASE_DIR=str(bundle),
            )
            command = ["bash", str(bundle / "launch.sh")]
        else:
            command = [
                sys.executable,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                self.model_path,
                "--served-model-name",
                release["model"],
                "--host",
                "localhost",
                "--port",
                str(port),
                *config.flags(),
            ]
        self.process = await asyncio.create_subprocess_exec(
            *command,
            env=env,
            stdout=self._log,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.returncode is not None:
                raise RuntimeError(
                    f"{self.label} exited with {self.process.returncode}; see {log_path}"
                )
            try:
                async with self.session.get(
                    self.endpoint + "/health", timeout=aiohttp.ClientTimeout(total=2)
                ) as r:
                    if r.status == 200:
                        self.release = release
                        self.on_status(
                            status="warming", release=release, target_release=None, **self.info
                        )
                        return
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(2)
        raise TimeoutError(f"{self.label} did not become healthy within {timeout}s; see {log_path}")

    async def stop(self):
        if self.process and self.process.returncode is None:
            self.on_status(status="stopping")
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self.process.wait(), 30)
            except asyncio.TimeoutError:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await self.process.wait()
        self.process = None
        if self._log:
            self._log.close()
            self._log = None
        self.release = None
        self.on_status(status="offline", release=None)

    async def healthy(self) -> bool:
        if not self.process or self.process.returncode is not None:
            return False
        try:
            async with self.session.get(
                self.endpoint + "/health", timeout=aiohttp.ClientTimeout(total=2)
            ) as r:
                return r.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False


def parameter_count(model_path: str) -> int:
    """Read safetensors headers only: no tensor allocation or model execution."""
    count = 0
    for path in Path(model_path).glob("*.safetensors"):
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if size > 100_000_000:
                raise ValueError("Unexpected safetensors header size")
            header = json.loads(f.read(size))
            for key, tensor in header.items():
                if key != "__metadata__":
                    n = 1
                    for d in tensor["shape"]:
                        n *= d
                    count += n
    if not 0 < count <= 32_000_000_000:
        raise ValueError(f"Model has {count:,} stored tensor parameters; need 0 < count <= 32B")
    return count


def validate_model(model_path, gpu_kind):
    if not model_path:
        raise ValueError("Set --model-path or CANARY_MODEL_PATH to the pinned Gemma snapshot")
    path = Path(model_path)
    config = json.loads((path / "config.json").read_text())
    if (
        path.name != SNAPSHOT
        or config.get("model_type") != "gemma4"
        or config.get("text_config", {}).get("num_experts") != 128
    ):
        raise ValueError(
            "Expected the pinned Gemma 4 26B A4B snapshot, not a Granite baseline or another model"
        )
    if gpu_kind == "a100-40gb":
        raise ValueError("This Gemma BF16 profile requires an 80GB GPU per engine")
    count = parameter_count(model_path)
    if not 24_000_000_000 < count < 32_000_000_000:
        raise ValueError("Unexpected parameter count for Gemma 4 26B")
    return count


def validate_parsers():
    # Registry imports may probe CUDA/NVML, so validate on the allocated GPU worker.
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    ToolParserManager.get_tool_parser("gemma4")
    ReasoningParserManager.get_reasoning_parser("gemma4")
