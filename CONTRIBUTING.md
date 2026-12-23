# Contributing to agricola

This guide describes how agricola's code is organized and the principles new code should
follow. The goal is code that is easy to read, easy to change, and trustworthy in the
numbers it produces.

## Development setup

```bash
uv sync --locked --dev       # install
uv run ruff check .          # lint
uv run ruff format .         # format
uv run pyright               # type check
uv run pytest                # tests (run from the repository root)
```

The tests keep compiled JAX kernels in `.jax_cache/` (see `tests/conftest.py`), so the
first run is slower than later ones. Delete the folder to clear it. `tests/README.md`
explains what each test file protects and when to add or remove a test.

CI runs lint, the format check, the type check, tests, and a wheel smoke test on every
push to `main` and `develop` and on pull requests.

## How the code is organized

```
src/agricola/
  cli/          command-line interface and input-file loading
  pipeline/     step 1 and step 2 orchestration and output writing
  validation/   checks on user inputs, with clear error messages
  models/       ridge and logistic ridge solvers (internal)
  statistics/   step 2 association test kernels (internal)
  io/           genotype and local-ancestry access
  numerical/    shared linear-algebra helpers, including the rank rules (rank.py)
  types.py      shared enums (trait type, test type)
```

Modules are layered from top to bottom as listed. `cli` calls `pipeline`; `pipeline` calls
`validation`, `models`, `statistics` and `io`; `models` and `statistics` may use
`numerical`; and `io` and `numerical` import nothing else from agricola. Imports only go
downward. A lower layer never imports from a higher one.

## Principles

### 1. Each function does one job you can name

If describing a function needs "and" several times, split it. A reader should be able to
follow what a pipeline does from the function names alone, without reading the bodies.

### 2. Every setting is defined in exactly one place

Group related options into a single config object that is validated once and passed
through, instead of threading many separate arguments through every layer. Adding an
option should mean editing one definition, not a chain of function signatures. Call
functions with many arguments using keyword arguments, never positionally.

### 3. Return results with names, not positions

When a function returns several values, use a `NamedTuple` or dataclass so callers write
`result.chisq_hom`, not `result[0]`.

### 4. Don't repeat logic, but don't force things together either

If the same few lines appear three or more times, turn them into one named helper. Two
similar pieces of code that do different jobs (for example, quantitative versus binary
trait kernels) can stay separate. Merging them should make the code easier to read, not
just shorter.

### 5. Keep the math separate from the plumbing

Code in `statistics/` and `models/` is pure: arrays in, arrays out. It does no file I/O,
logging or option parsing. `pipeline/` decides what to run and handles I/O. This lets the
math be tested against references in isolation and lets the orchestration change without
risk to the results.

### 6. Validate at the edges, then trust the data

Check user input once, where it enters (`cli/data.py`, `validation/`), and fail early with
a message that says what is wrong and in which file. Inner functions can then assume valid
inputs and stay simple.

### 7. Numerical code has its own rules

- Keep p-values in log10 space. Never compute `10**log10p` and transform the result.
- Don't assume float64. JAX runs in float32 unless `--double-precision` is set.
- Test numerical code against an independent reference, such as an analytic value, a
  direct formula, or a complete-case refit. Stored fixtures in `tests/data` only catch
  changes, not bugs that were already there.
- Keep JAX code shape-stable. Use masks instead of boolean indexing, so each block
  compiles once.
- Decide rank deficiency (dropping collinear or constant columns) only with the helpers
  in `numerical/rank.py`. Its module docstring explains the rule and where it is used.
  Don't write a new tolerance inline.
- When following an established method (regenie, Tractor), check its source and
  document any deliberate difference.

### 8. A refactor changes structure, never results

Before restructuring code, make sure tests pin down its current outputs. Every refactor
commit must reproduce them. If a number changes, that is a bug fix and gets its own
commit and changelog entry.

### 9. Small commits, each one complete

Each commit makes one logical change, includes its tests, and passes CI on its own. Use
[Conventional Commits](https://www.conventionalcommits.org/): `fix:`, `feat:`, `docs:`,
`refactor:`, `test:`, `ci:`, `chore:`.

### 10. Names and docstrings describe the data

Names say what a value is (`observed`, `allele_G_mask`), not how it was computed.

- Every module, class, function and method has a docstring. A trivial private helper
  needs only a one-line summary; anything with non-obvious inputs uses the Google style
  with `Args:` and `Returns:` (and `Raises:` where useful).
- The summary is one line ending in a period.
- An argument's description says what the value is, then its shape, and units where
  they matter: `Y: Phenotypes, residualized on covariates, (N, P).` or
  `log10p_het: Joint test of the ancestry-specific effects, log10 p-value, (B, P).`
- When several functions share the same arguments (the step 2 kernels), document them
  once in the module docstring rather than in every function.
- Comments explain *why*, not *what*, and use a single `#`. Don't add comments that
  restate the next line.
- Use section banners (`### ───` / `### Title` / `### ───`) only in modules that hold
  several distinct groups, and always give them a title. A focused module needs none.

ruff's docstring rules (`D`, Google convention) check public names in CI; the rest of
this list is a convention.

### 11. Public and internal are clearly separated

The public interface is the CLI and the documented Python functions `step1` and `step2`.
Changing those needs care, a changelog entry, and a version bump that follows semver.
Everything else is internal and may change freely. Mark internal names with a leading
underscore, or leave them out of a module's `__all__`.

## Workflow

- Work on `develop`. `main` only receives releases.
- Versions follow [semver](https://semver.org/): a new option or output is a minor
  release, fixes only are a patch release, and breaking changes to the public interface
  are a major release.
- To release: bump the version in `pyproject.toml` and `uv.lock` and add a
  `docs/changelog.md` entry in one `chore: bump version to X.Y.Z` commit on `develop`.
  Then push and wait for CI, fast-forward `main`, and push a `vX.Y.Z` tag. **Pushing the
  tag publishes to PyPI immediately, and a published version cannot be replaced.**
