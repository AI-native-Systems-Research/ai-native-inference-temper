# Shared research notes

The public artifact is a reusable explanation of an optimization. It must work from its text alone: a reader needs no run directory, frozen bundle, private checkout or source commit from this project.

The researcher supplies a `writeup.json` when submitting a trial:

```json
{
  "slug": "granite-a100-decode-cuda-graphs",
  "title": "Decode CUDA graphs for Granite on A100",
  "what_changed": "Explain the precise difference from the baseline.",
  "why_it_worked": "Explain the mechanism, clearly separating hypothesis from established evidence.",
  "how_it_works": "Explain the execution path and configuration choices.",
  "limitations": "State workload, quality and generalization limits; distinguish total and incremental gains."
}
```

Use `lab_client trial --candidate candidate --direction ... --hypothesis ... --writeup writeup.json`. The supervisor requires two fresh guarded comparisons with at least 10% E2E TPS gain. It supplies the actual measurements, model/runtime, warm-up protocol, baseline launcher, measured candidate text files and a complete standalone benchmark. The public filename is `breakthroughs/<slug>.md`, with no run ID or timestamp. Reuse the topic slug for later evidence about the same optimization; Git history retains earlier revisions. New techniques should use distinct descriptive slugs.

For binary or large generated artifacts, add `source_files`, a map from `candidate/relative-file` to complete source text, and `build_commands`, the commands that rebuild the artifacts and install any extra dependencies. Commands cannot assume a private checkout. Source already present in the measured bundle cannot be replaced with different text. Research freedom and the one-GPU limit are unchanged.

Incomplete notes remain in the private outbox with `needs_documentation`, an explanation, and the measured evidence. They do not discard a qualifying production candidate. Repair a note with `lab_client document --note-id <id-without-json-suffix> --writeup writeup.json`; this formats and retries publication without repeating GPU measurement. Connectivity failures retain a pending Markdown note for `publish-notes` to retry.

### Local-only mode (`--no-auto-publish`)

With `CANARY_NOTES_REMOTE` or `--notes-remote` configured, qualifying breakthroughs are published automatically during `trial` and `document` calls. Without a configured repository, notes stay local. Pass `--no-auto-publish` to `canary-vllm research` or `lsf/submit.py` to keep formatted Markdown notes and measured evidence strictly local under `<run-dir>/notes-outbox/` without cloning or pushing to the remote repository (for example, during exploratory runs, pilots, or on hosts without remote write access).

When `--no-auto-publish` is active, the researcher prompt also instructs the agent not to publish or run `publish-notes`. After reviewing the generated notes locally, an operator can publish them explicitly with:

```bash
python -m canary_vllm.cli publish-notes --run-dir /path/to/run
```

Research prose must not claim a numerical result before it has been measured. The supervisor inserts the numbers and correctness-check counts. A hypothesized explanation should be labeled as such; the note should explicitly distinguish a microbenchmark improvement from an incremental serving improvement. Credentials, private prompts, run paths and opaque artifact references do not belong in notes.
