# GitHub Actions unit tests

The [Unit tests workflow](../.github/workflows/tests.yml) runs on pushes to
`experiment/cliff-trap-fixed-replay` and pull requests targeting `main` when
the diff touches source, scripts, tests, configurations, test fixtures,
dependency files, or the workflow itself. GitHub path filters can omit
docs-only changes. The job uses a GitHub-hosted Linux x86-64 CPU runner with
Python 3.14.4 and a 15-minute timeout. The checkout includes Git history for
tests that compare tracked fixtures against pinned revisions.

From a clean checkout, use an activated Python 3.14.4 virtual environment on
Linux x86-64 and run these commands from the repository root.

```bash
repo_root="$PWD"
install_dir="$(mktemp -d)"
(
  cd "$install_dir" &&
  python -m pip --isolated install --only-binary=:all: --index-url https://pypi.org/simple -r "$repo_root/.github/ci/requirements.txt" &&
  python -m pip check
) && env MPLBACKEND=Agg MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -m unittest discover -s tests -v
```

The temporary install directory keeps pip clear of the frozen root
`pyproject.toml`. CI applies separate Linux CPU dependency pins and verifies
the official PyTorch CPU wheel hash. PyYAML supplies package metadata used by
the protocol tests. The job exercises the unit suite and its tracked fixtures.
Research runs and report regeneration are outside its scope.
