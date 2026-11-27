# Contributing

Bug reports, questions and pull requests are welcome.

## Setting up

```bash
git clone https://github.com/El-euchidali/eulix
cd eulix
pip install -e ".[test]" ruff
```

JAX is optional: the JAX tests are skipped when it is not installed.

## Before opening a pull request

```bash
ruff check src tests examples
ruff format src tests examples
pytest
```

- Add a test for every change in behaviour. Exact results are compared with GUDHI or with the definition written
  directly in the test, gradients are checked numerically.
- Keep the core functions free of calls that only one array library has. If a faster path needs one, keep the
  generic computation as a fallback.
- Add a line to `CHANGELOG.md`.

## Reporting a bug

Please include a short script that reproduces it, the output you get, the output you expect, and the versions of
eulix and of the array library you use.
