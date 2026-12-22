# AGENTS.md

Guide for AI coding agents (and humans in a hurry) working on **GalaxyChop**:
a Python package for the dynamic decomposition of simulated galaxies
(bulge/disk, and so on) from particle data.

- Repository: https://github.com/vcristiani/galaxy-chop (default branch
  `master`, development happens in `dev`)
- Documentation online: https://galaxy-chop.readthedocs.io
- Python `>= 3.11, < 3.16`. License: MIT.

## Where things are

| Path | What lives there |
|---|---|
| `galaxychop/core/` | `Galaxy` and the particle sets (`galaxy.py`), stellar dynamics (`sdynamics.py`), maps (`maps.py`), plots (`plot.py`) |
| `galaxychop/preproc/` | Pre-processing: centering, alignment, cropping, potential energy |
| `galaxychop/decomposers/` | Decomposition models: `kmeans`, `gaussian_mixture`, `histogram`, `threshold`, `template_transfer`, and their base classes in `core/` |
| `galaxychop/io.py`, `pipeline.py`, `cli.py` | HDF5 input/output, the pipeline, and the `gchop` command line |
| `galaxychop/utils/`, `constants.py` | Helpers and constants |
| `tests/` | Mirrors the layout of `galaxychop/`. Test data in `tests/datasets/` |
| `docs/source/` | Sphinx documentation (local copy of what is published online): `installation.rst`, `hdf5_format.rst`, `api/` (one page per module), `tutorials/` (notebooks) |
| `CHANGELOG.md` | User-facing changes, newest version first |

When you need to understand a feature, read the local docs before guessing:
`docs/source/hdf5_format.rst` describes the HDF5 file format and
`docs/source/tutorials/` shows the intended usage end to end. The README is
also the front page of the documentation.

## Setup and everyday commands

```bash
pip install -r requirements_dev.txt     # editable install + dev tools
pytest tests/core/test_sdynamics.py     # run the tests of one module
pytest tests/ -m "not slow and not plot"
tox -e py312                            # tests on one Python version
tox -e style,docstyle                   # linters
tox -e make-docs                        # build the docs
```

The full suite takes a few minutes. Almost all of it is
`tests/decomposers/core/test_decomposed_plot.py` (around two minutes), so
prefer running only the modules you touched, and the whole suite once at the
end. Markers: `slow`, `plot`, `model` (see `pyproject.toml`).

`tox` is the reference for what CI runs (`.github/workflows/tests.yml` calls
one tox environment per job): `py311` to `py315`, `style`, `docstyle`,
`check-testdir`, `check-headers`, `check-apidocsdir`, `make-docs` and
`coverage` (minimum 90 %, Python 3.12).

## Conventions that CI enforces

- **Formatting:** `black` with line length 79, plus `flake8` with
  `flake8-import-order` (config in `.flake8`).
- **Docstrings:** NumPy convention (`pydocstyle --convention=numpy`) for
  everything in `galaxychop/`.
- **File header:** every `.py` file in `galaxychop/` and `tests/` starts with
  the license header in `.header-template` (`check-headers`).
- **Test layout:** each module `galaxychop/a/b.py` has `tests/a/test_b.py`
  (`check-testdir`).
- **API docs layout:** each module has its page under `docs/source/api/`
  (`check-apidocsdir`). If you add a module, add its test file and its API page.
- **Docs build with warnings as errors** (`sphinx-build -W`). Keep the
  README free of relative links: it is rendered as the docs front page.
- Add a line to `CHANGELOG.md` for any user-visible change.

## Things worth knowing

- Particle arrays carry `astropy` units and are exposed read-only; build a
  new galaxy with `galaxychop.mkgalaxy(**gal.disassemble())` instead of
  mutating one.
- NumPy 2 is required and recent NumPy versions turn array-to-scalar
  conversions into errors: index explicitly (`a[0]`), do not assign a
  length-1 array to a scalar slot.
- `h5py` may have no wheel for the newest Python, so `pip` compiles it. That
  needs a C compiler, `libhdf5-dev` and the Python headers (`python3.X-dev`).
  See `docs/source/installation.rst`.
- Releases: publishing a GitHub release triggers
  `.github/workflows/publish.yml`, which tests, builds and uploads to PyPI.
  PyPI never accepts the same version twice, so do not publish casually.
- Do not commit generated files: `docs/source/_dynamic/`, `.tox/`, `build/`,
  `result_images/`, or scratch notebooks.
