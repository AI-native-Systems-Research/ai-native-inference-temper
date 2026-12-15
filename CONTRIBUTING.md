# Contributing

Create a Python3.12 environment and install `.[dev]`. Run `python -m pytest -q -m 'not replay'`, `ruff check .`, and `ruff format --check .`. Build the frontend with `npm --prefix web ci` and `npm --prefix web run build`. Install a compatible recording provider separately to run replay-marked tests.

Keep infrastructure inputs and credentials outside source. Use fake scheduler/HTTP workers for automated tests and operator-authorized resources for live checks. Preserve manual approval, matching hardware, warm-up and measurement requirements. Do not weaken guards to make a benchmark pass.

Before publication run the public export scan using your external private-pattern policy. Publish fresh reviewed history, with no generated runs, receipts, screenshots, model weights, captured requests or credential files.
