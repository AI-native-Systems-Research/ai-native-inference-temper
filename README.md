# Temper: An AI-Native System for Workload-Driven Inference Optimization

Temper implements the **AI-Native Systems (AINS)** architecture to continuously adapt and optimize LLM inference systems for their real-world workloads.

Through a closed loop of AI-driven opportunity discovery, optimization, and validation, Temper aims to evolve inference systems based on their actual usage patterns, underlying hardware, and performance objectives, rather than relying solely on static, general-purpose optimizations.

<p align="center">
  <img src="AINS_Design.svg" width="90%"
       alt="Temper's closed-loop architecture for workload-driven inference optimization">
  <br>
  <em>Temper's closed-loop architecture for workload-driven inference optimization.</em>
</p>

## Quick Start

```bash
uv sync
```

## Background

Temper builds upon the AI-Native Systems vision and architectural principles introduced and refined in our previous work:

- [AI Native Systems: Autonomous Evolution at Machine Speed](https://ai-native-systems-research.github.io/ai-native-systems-research/blog/2026/04/21/ai-native-systems-autonomous-evolution-at-machine-speed/) — April 2026. Introduces the vision and foundational architecture of continuously evolving AI-Native Systems.
- [AI-Native Systems, Six Months In: What We've Learned Building the Loop](https://ai-native-systems-research.github.io/ai-native-systems-research/blog/2026/08/27/ai-native-systems-six-months-in-what-weve-learned-building-the-loop/) — August 2026. Refines the architecture based on practical experience, establishing opportunity discovery, disciplined experimentation, validation, and a persistent world model as its core components.


# Canary vLLM

A live serving experiment with two production GPUs and one development GPU. A Codex researcher explores serving optimizations on CPU, allocates one GPU for measurements, and proposes a frozen candidate. Both serving replicas retain the baseline until a user approves that exact change.

The controller warms each measurement phase, compares paired requests, gradually expands candidate exposure, and replaces the remaining baseline replica. After promotion the deployed configuration becomes the next round's baseline, while research continues.

## Quick demo

The local simulator demonstrates routing, approval/rejection, rollout and continuing rounds without GPUs. Its timings are fixtures.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev]'
npm --prefix web ci
npm --prefix web run build
python -m canary_vllm.cli simulate --run-dir /tmp/canary-demo --port 8765 --loop --keep-serving
```

Open `http://localhost:8765/`. The UI shows research direction, code/configuration on each GPU, animated routing, measurements, agent chat and manual deployment review.

## Runtime setup API

| Input or behavior | LSF | Kubernetes / OpenShift |
|---|---|---|
| Launcher | `lsf/submit.py` | `k8s/submit.py` |
| Connection | Operator's authenticated LSF environment | Operator's authenticated `oc` context |
| Serving GPUs | One two-GPU job | Two separate one-GPU StatefulSets |
| Research | CPU supervisor plus one bounded GPU job | CPU supervisor plus one bounded GPU Job |
| Shared storage | Operator-provided shared paths | Existing operator-provided RWX PVC |
| Coding workloads | Prepared Docker workload host | Native CPU task and evaluation Pods |
| Model | Operator-provided identical snapshot | Operator-provided identical snapshot |
| Credentials | External private Codex home/setup | Existing Secret mounted only into the CPU researcher |
| Submission | Render, review, add `--submit` | Render, review, add `--submit` |
| Cleanup | Confirmed scheduler job IDs | Confirmed creation UID receipt |

The current Gemma 4 26B A4B profile uses matching A100 80GB or H100 80GB devices. The application requests at most three GPUs: A, B and one development worker. Research holds no GPU while planning. Namespace-wide enforcement is supplied by the operator's quota/admission policy. The launcher preserves existing workloads and quotas.

```bash
python lsf/submit.py \
  --repo "$PWD" --runs /shared/canary/runs --env /shared/canary/env \
  --gpu-kind h100-80gb --model-path /shared/models/gemma/snapshot \
  --benchmark-manifest /shared/canary/benchmark \
  --opencode-binary /shared/bin/opencode --codex-home /shared/private/codex

python k8s/submit.py \
  --namespace "$PROJECT" --run-id canary-001 \
  --image "$RUNTIME_IMAGE_DIGEST" --workload-image "$RUNTIME_IMAGE_DIGEST" \
  --source-commit "$SOURCE_COMMIT" --pvc "$CANARY_PVC" \
  --gpu-kind h100-80gb --gpu-node-selector "$GPU_SELECTOR" \
  --model-path /canary/models/gemma/snapshot \
  --benchmark-manifest /canary/benchmark --opencode-binary /canary/bin/opencode \
  --codex-secret "$CODEX_SECRET" --codex-auth-mode codex-home \
  --output-dir /tmp/canary-001
```

All paths, projects, images, device selectors, SSH hosts and credential sources are supplied by the operator. Choose `--codex-model` for your configured provider. Use `--live-rps 0.2` for the weak eager demo baseline; startup validates twice the offered rate. Live warm-up lasts at least three minutes and excludes its traffic from performance evidence.

The LSF run browser uses explicit `--ssh-host`, `--lsf-runs` and optional `--lsf-python`; it has no deployment-specific SSH alias or storage default. See [LSF deployment](docs/deployment.md) and [OpenShift deployment](docs/kubernetes.md).

`canary-vllm research --resume --run-dir <existing-run>` resumes a stopped or failed standalone researcher in a CPU job with its original configuration and saved session/workspace. It remeasures the baseline and preserves edits, findings, and approvals. Fresh runs need a new directory; `--loop`, production restart, and abrupt-kill recovery are unsupported.

## Recording and benchmark integration

Real traffic comes from OpenCode agents working on pinned SWE-bench Verified tasks. Official repository tests determine solved status, independently of agent exit status or server speed. The native runtime gives agents and graders separate ephemeral checkouts; only patches, configuration, logs and reports persist.

Install a compatible `vllm_replay` provider separately into a live runtime. No private provider repository, credential or source is included in this project. The adapter uses `vllm_replay.proxy.TraceWriter`, `DEFAULT_REDACT_HEADERS`, and `vllm_replay.replay.load_requests`; the image context builder accepts an operator-provided checkout and revision. This dependency is unnecessary for the simulator or public CI tests.

Capture retains request bodies and relative arrival timing. Sealed windows are immutable. Typed context rejections by the original baseline are excluded from replay eligibility; unknown failures and candidate-only incompatibilities are retained. Shared context rejections remain in raw logs but cannot satisfy valid-pair minimums. `excluded_context_pairs`, `engine_errors` and `excluded_context_requests` expose these distinctions.

## HTTP API

Both live runtimes expose the gateway on port 8765. Use your private SSH tunnel or `oc port-forward service/canary-RUN_ID 8784:8765 -n "$PROJECT"` to view it. Dashboard/control authentication uses the run's private access token; inference uses a separate traffic token.

| Endpoint | Behavior |
|---|---|
| `GET /healthz` | Process health |
| `GET /readyz` | Live health of loaded serving replicas |
| `POST /api/login` | Establish dashboard session using the run token |
| `GET /api/state`, `/api/events`, `/api/report` | State, SSE updates and evidence |
| `POST /api/control/{action}` | Pause, resume or return to baseline |
| `POST /api/review` | Approve/reject the exact current `review_id`; stale identities are rejected |
| `POST /api/chat` | Queue guidance for the research agent |
| `POST /v1/chat/completions` | OpenAI-compatible text/tool requests with optional SSE |

`ResearchScheduler` in `gpu_jobs.py` defines render, submit, status and cancel operations; LSF and Kubernetes adapters share measurement and ownership logic. Same-release failover preserves both attempts and response timing. Offline replicas recover through full warm-up, including when a dead child retains old release metadata.

## Breakthrough notes

Set the non-secret `CANARY_NOTES_REMOTE` or launcher `--notes-remote` to your own repository. Configure Git authentication separately. Without a target, qualified notes remain in the local outbox. No default publishing destination is configured.

A repeat-validated live improvement of at least 10% E2E TPS produces a self-contained Markdown note describing changes, mechanism, code, measured gains and limits. E2E TPS is output tokens divided by summed request latency; aggregate output TPS is a different offered-load-sensitive metric. See [note format](docs/research-notes.md).

## Development and public export

```bash
python -m pytest -q -m 'not replay'
ruff check .
ruff format --check .
python -m build --sdist
python scripts/public_export.py --output ../canary-vllm-public --deny-patterns "$PRIVATE_EXPORT_POLICY"
```

Run the replay-marked tests after installing your compatible provider. The exporter scans source, rejects secrets/address literals and configured private patterns, writes a file-hash manifest, and copies no Git history or generated runtime data. Publish the clean export rather than the private development history. See [public release](docs/public-release.md).
