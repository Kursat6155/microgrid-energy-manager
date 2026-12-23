# Contributing

Thanks for your interest in improving `mgems`.

## Development setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check .
```

## Guidelines

- Keep the simulator and cost function as the single scoring authority: every
  controller must be evaluated through `mgems.sim`.
- Keep runtime dependencies minimal (NumPy, SciPy, Matplotlib). Do not add a
  dependency without a clear need.
- Never commit the OPSD load file (`data/load/` is ignored); use
  `tools/fetch_load.py` instead.
- Do not invent results, statistics or benchmarks. Any illustrative data must
  be labelled as illustrative.
- Add tests with hand-computed or textbook reference values and explicit
  tolerances.
- Run `ruff check .`, `pytest -q`, every script in `examples/`, and
  `python tools/check_readme.py` before opening a pull request.
- Write in English and do not include personal contact details or local
  absolute paths in files.

## Reporting issues

Use the issue templates under `.github/ISSUE_TEMPLATE/` and include a small
reproducible example.
