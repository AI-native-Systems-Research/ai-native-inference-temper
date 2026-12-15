# Kubernetes and OpenShift deployment

Use an existing authenticated `oc` context. Select your own project, RWX PVC, pinned runtime image, model snapshot, benchmark manifest, OpenCode binary and researcher Secret. The launcher does not create projects, modify quotas, or alter existing workloads. Application allocations are limited to three GPUs; broader enforcement belongs to operator-managed admission/quota policy.

## Prepare the runtime

Build the dashboard, then prepare an image context from source and an operator-supplied compatible recording provider:

```bash
npm --prefix web ci
npm --prefix web run build
python k8s/build_context.py --repo "$PWD" \
  --recorder-source "$RECORDER_SOURCE" --recorder-commit "$RECORDER_COMMIT" \
  --output /tmp/canary-image-context
```

Build `k8s/Containerfile` from that context, supplying the source commit. The context contains no credentials. Keep authenticated dependency access outside image build arguments and source files. A private staged runtime prefix is also supported when an image registry is unavailable.

Prepare private Codex authentication out of band. A researcher Secret may contain `auth.json` and provider `config.toml`; only the CPU researcher mounts them. Optional Git credentials use a separate Secret with a deployment key and trusted host keys. Never put actual credential contents in manifests tracked by Git.

## Render and submit

The README defines every setup input. `--gpu-node-selector` is an operator-selected label expression; a hostname selector can place matching GPU roles on one schedulable host to reduce measurement variability. The runtime validates actual device model and memory.

Render into a fresh private output directory and inspect the manifests before adding `--submit`. An immutable run owner rejects concurrent launches. Native task image/tool preflight completes before serving GPUs are requested. A/B each run in a one-GPU StatefulSet with independent authenticated engine RPCs; the gateway, researcher and workload coordinator run on CPU. The researcher submits at most one GPU Job at a time.

## Safe cleanup

Rendered manifests describe intent, not ownership. Do not delete the manifest directory after a failed or concurrent launch. Each confirmed create response records the resource name, namespace and UID in `submission.receipt.json`, including partial successful submissions.

```bash
python -m canary_vllm.kubernetes_cleanup \
  --namespace "$PROJECT" --receipt /tmp/canary-001/submission.receipt.json
```

Cleanup verifies all current identities before deleting, uses UID preconditions and foreground propagation, stops supervisors and serving replicas before releasing their owner lock, and refuses replaced or foreign resources. An empty receipt deletes nothing. Existing PVCs, model storage, operator Secrets, namespaces and unrelated resources are never part of the receipt.

Keep output directories, receipts, access tokens and generated run data private. Use a localhost port-forward to view the existing gateway; the UI does not provision infrastructure.
