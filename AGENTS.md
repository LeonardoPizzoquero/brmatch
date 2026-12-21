# AGENTS.md

Guidance for AI coding agents (and humans) working **on** this repository.
To **use** brmatch as a tool, read [`llms.txt`](llms.txt) and the
[skill](skills/brmatch/SKILL.md) instead.

## Project in one paragraph

brmatch finds records that describe the same person in Brazilian data. It
validates and normalizes documents and contact fields, compares names with
Portuguese-aware rules, scores record pairs with explainable evidence, and
clusters them. A synthetic data generator with known duplicates provides the
benchmark. The library is stdlib-only, and ships with a CLI and an MCP server.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[mcp,dev]"
```

On Windows, if the repository path is very long, create the virtualenv in a
short path: some DLLs fail to load from long paths.

## Checks (all must pass before a commit)

| Command | What it checks |
|---|---|
| `ruff check .` | lint (pycodestyle, pyflakes, isort, bugbear, pyupgrade, naming, pylint subset) |
| `ruff format --check .` | formatting (run `ruff format .` to fix) |
| `mypy` | strict type checking of `src/brmatch` |
| `pytest --cov` | tests (~10 s); fails below 90% coverage |
| `brmatch benchmark` | synthetic quality table; run after any change to matching, text or the generator |
| `python benchmarks/tse.py --states SE AL PB` | real-data quality on the **development** states (needs `--download` once) |

## Layout

| Path | Contents |
|---|---|
| `src/brmatch/documents.py` | CPF, CNPJ (numeric and alphanumeric), phone, CEP, date, e-mail |
| `src/brmatch/text.py` | accents, name tokens, phonetic key, Jaro-Winkler, name similarity, streets |
| `src/brmatch/matching.py` | column aliases, `Features`, blocking, evidence scoring, clustering, baselines |
| `src/brmatch/batch.py` | batch rules: rarity (expected chance coincidences) and ambiguity, counted in people |
| `src/brmatch/coincidence.py` | how many other people would match this well by chance; the last batch rule |
| `src/brmatch/synthetic.py` | fictional people, corruption profiles (`standard`, `shifted`) |
| `src/brmatch/evaluation.py` | pairwise precision, recall and F1 |
| `src/brmatch/benchmark.py` | benchmark used by the CLI and the README |
| `src/brmatch/io.py` | CSV with `,`/`;` detection |
| `src/brmatch/cli.py`, `mcp_server.py` | CLI and MCP tools |
| `evolab/tse-candidates/` | evolab problem on real TSE data; its README lists which elections and states are dev, which are the unused holdout, and the result of every round |
| `examples/evolab/` | evolved candidates, including rejected ones with the reason |

## Conventions

- **English only in code**: identifiers, comments, docstrings, commit messages, CLI
  output. Portuguese appears only as data (names, column aliases) and in `README.pt-BR.md`.
- **No real personal data**, ever: not in tests, examples, fixtures or issues. Use the
  generator. The documents in tests are public examples or synthetic.
- **Explainability is a feature**: every scoring rule produces an `Evidence` with a
  readable outcome. Don't add opaque score adjustments.
- **Benchmark honesty**: the generator and the matcher must not be tuned together in
  the same change. When you add a corruption to the generator, measure first, then
  improve the matcher in a separate change, and report both numbers.
- **Held-out states are sacred**: tune only on the development states (SE, AL, PB). The other 23
  states of the 2020-2024 TSE benchmark were used once for the published result; re-running them
  to pick rules turns them into development data. For a fresh test, use another pair of elections
  (e.g. 2016-2020) and say so.
- **A rule enters the library only if it wins on the evolab holdout**, validated once by a human
  (`evolab validate <id>`). Rejected candidates go to `examples/evolab/` with their numbers.
- **TSE data never enters the repository**, not even samples. Report aggregates only.
- **Library stays stdlib-only.** `mcp` is an optional extra imported lazily by the CLI.
- **Types:** full annotations; `mypy --strict` must pass.
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`).

## Definition of done

1. All checks in the table above pass locally.
2. New behaviour has tests; bug fixes have a regression test.
3. If matching quality moved, the README results table is updated with `brmatch benchmark` output.
4. Docs updated: README (both languages), `llms.txt` and the skill if the CLI or MCP surface changed.
