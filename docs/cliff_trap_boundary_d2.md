# 04D2 audit of saved online and target readouts

This exploratory audit uses the completed 04B, 04C and 04D archives. It runs no
updates. The original 04D analysis is the primary evidence. Read the
[decision note](../results/cliff_trap_boundary/04D2_v1/NOTE.md) and
[figure source map](../results/cliff_trap_boundary/04D2_v1/panel_sources.csv)
for the readout comparison.

Use the archived experiment environment with NumPy, CPU PyTorch, Matplotlib,
pandas and the PyYAML distribution metadata available. The command accepts
`--04b`, `--04c` and `--04d` input overrides. Choose a fresh output path.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m scripts.run_cliff_trap_boundary_d2 --output results/cliff_trap_boundary/04D2_v1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m scripts.run_cliff_trap_boundary_d2 --output results/cliff_trap_boundary/04D2_regenerated --compare-tables results/cliff_trap_boundary/04D2_v1
python -m unittest discover -s tests -p 'test_cliff_trap_boundary_d2*.py' -v
python -m unittest discover -s tests -v
ruff check --isolated --no-cache scripts/run_cliff_trap_boundary_d2.py scripts/package_cliff_trap_boundary_d2.py src/cliff_trap_boundary_d2_*.py tests/test_cliff_trap_boundary_d2*.py
```

The repository has no valid Ruff configuration. The recorded lint pass used
Ruff 0.15.7 in a separate environment with the stock rules. The run verification
contains the pinned 04D revision, the archived source and input checks, the
independent complete-block joins, and the per-table checksums.
