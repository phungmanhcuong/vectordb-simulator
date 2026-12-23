# Contributing

## Setup

```bash
git clone https://github.com/phungmanhcuong/vectordb-simulator
cd vectordb-simulator
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]" ruff
pytest -q && ruff check .
```

The tests need no server: the answers of the real services are fixtures in `tests/fixtures`.

## Rules

- **The real service decides.** A behaviour goes in with a scenario and its recording from the real service. Do not
  write an answer from the documentation or from memory.
- **Held-out files stay held out.** A held-out file is scored once; a fix for something it found goes in with a new
  scenario file.
- **Tests are stories.** Each test tells what a user can rely on, with mockkit's `story` fixture: a one-line docstring, then
  Given, When and Then. After a change write the document again: `pytest --mockkit-stories=docs/stories.md`.
- **Say what is not covered.** New gaps go into `docs/limits.md`.
- One commit per change, in the imperative.
