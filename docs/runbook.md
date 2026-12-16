# Operating a canary experiment

Start A and B on the same baseline. Warm both in parallel, calibrate single-replica capacity and collect fresh A/A evidence before comparing an optimization. A baseline mismatch triggers additional warm-up and investigation while baseline traffic continues; it is not an optimization win.

The research agent explores on CPU and allocates one matching GPU for bounded experiments. Qualified candidates remain frozen while later research continues. Inspect the exact change, measured evidence and limitations before approving or rejecting it in the UI. Rejection discards that candidate. Approval allows preparation and shadow validation before gradual cohort exposure.

Each measured phase has at least three minutes of warm-up. Warm-up samples do not enter gates. Required sample counts, latency/reliability guards and the uncertainty interval determine expansion. Shared input-context rejections remain in raw counts but cannot count as valid performance pairs; candidate-only and unknown failures remain failures.

During candidate loading one healthy serving GPU handles inputs at the validated rate. After successful full exposure the other replica is replaced. A completed deployment becomes the next baseline and starts another round; research continues. Pause/resume and return-to-baseline controls remain available.

Inspect retained request, gate, benchmark and job records for failures. Official grading distinguishes task success from agent exit status. Check worker health and loaded release identity during recovery, and preserve full warm-up before marking a recovered replica ready. Stop only confirmed scheduler identities or use the Kubernetes ownership receipt cleanup command.

## Claude Code researcher

Codex remains the default. To use Claude Code (including a compatible GLM provider), select `--research-backend claude-code --claude-model <exact-model-id>`. Use `--claude-binary` to point to an operator-pinned executable with headless `stream-json` support; it must be available in the selected CPU runtime. The stock Kubernetes image does not install Claude Code. Supply a compatible image or an executable on the mounted runtime PVC.

- **LSF:** Pass an existing private `--research-env-setup` script that exports either `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN`, and `ANTHROPIC_BASE_URL` if the provider needs it. The submitter checks the configured binary/model before submitting serving GPUs. Keep the setup file outside source and run artifacts.
- **Kubernetes:** Pass `--claude-secret` naming an existing Secret with exactly one of those credential keys and, optionally, `ANTHROPIC_BASE_URL`. Only the CPU researcher and its bounded preflight Job receive these variables. The launcher waits for the CPU probe to succeed before creating serving replicas.

Claude Code receives guidance at turn boundaries. Standalone `research --resume` requires a saved transcript, the same private `--claude-home` (or `CLAUDE_CONFIG_DIR`), and the original run inputs. Kubernetes launches research in continuous mode with Pod-local session storage by default; a replacement Pod does not restore that storage. The private `researcher-trace.jsonl` contains lifecycle metadata only. Keep both the Claude session directory and run directory private: they still contain conversation history or research artifacts.
