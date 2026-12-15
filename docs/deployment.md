# LSF deployment

Use an authenticated login environment with `bsub`, `bjobs` and `bkill`. Provide a clean checkout, prepared Python environment, shared run/model/benchmark paths, pinned OpenCode executable, and private Codex authentication. A compatible recording provider must be installed for real coding traffic.

Render with `python lsf/submit.py` using the inputs in the README, inspect the generated LSF scripts, and add `--submit`. The workload preflight gates GPU allocation. A/B share one two-GPU production job. The researcher runs on CPU and submits one exclusive bounded GPU job for each useful measurement, then releases it before analysis.

Use operator-provided queue, reservation and workload-host settings. No site-specific hostname, account, storage path or queue is assumed. Live experiments require matching hardware and sufficient single-replica capacity at the validated low offered rate.

For the persistent local run browser, provide the SSH host and remote run directory explicitly. Authenticate SSH using your normal tooling; infrastructure credentials do not enter the application. Manage only confirmed job IDs from the run's job records, and inspect status before cancellation. Keep private run data and credential homes outside the source checkout.
