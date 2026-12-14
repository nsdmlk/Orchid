# 04E handoff for Erik and Ilya

The constant −10 experiment remains primary. 04E studies the exact population and fixed-replay backup, including conditional simulation of the 04B masks. The recommendation is to stop after this study. The action-switch endpoint has poor resolution for this ten-block design. A later paired signed-gap study is worth considering only if the remaining question is whether a fitted learner transmits the ideal reward-law change to its learned values at the existing training budget.

## Candidate 04E2 design if separately chosen

| Item | Frozen candidate |
| --- | --- |
| Blocks | All ten `constructed-b00-k8` through `constructed-b09-k8`, 04B `arm=event_count`, `mask_design=ordinary`, original order with blank order field |
| Fit key | `(block, loss_law, architecture)`, with laws `constant` and `pareto`, and architectures `dqn` and `table` |
| Dataset | 800 hazard rows, eight forced events, 200 rows at each other active pair, true scoring hazard .010 |
| Update | Huber 14, ordinary ten-head masks, 64 rows per batch, first 3,000 archived batches, 04B initializations and update settings |
| Budget | 10 blocks × 2 laws × 2 architectures = 40 fits and 120,000 updates, on the existing CPU setup |
| Primary fitted readout | Per-architecture mean of block-paired online signed-gap differences, Pareto minus constant, at update 3,000 |
| Mechanism comparison | Compare each fitted difference with its solved masked ideal on the same retained rewards. Report block signs, paired errors and mean, with complete-block denominators. Report the online action switches and whole-policy losses descriptively, and record the target separately as hypothetical. |

Use the model seed, replay seed, ordered event map and content hashes in `input_datasets.csv`. Both fits in a pair start from identical architecture-specific initial state and see identical ordered batches. Copy the reward column and replace only the eight catastrophe rewards. Use the original outcome-permutation order, and round each reward once to its float32 replay representation. Assign one severity per event across all heads and its repeated replay uses. For the constant law set every severity to 10. For the Pareto law use `C_MIN * (1 + rng.pareto(3, size=8))` in float64 with `C_MIN = 20/3`. Score each greedy full policy in its own p=.010 game. The two games share expected-return policy values. Keep the final signed gaps even when both acting policies choose safe.

Reserve the independent 04E2 entropy `2026121404020201`. For block `b` use `np.random.SeedSequence(2026121404020201, spawn_key=(b,))`, `np.random.default_rng` and PCG64. The ten keys are `(0,)` through `(9,)`. Share each severity list across architectures. These streams are reserved without initializing their generators or examining their draws in 04E. Source and replay seeds stay the archived 04B values. Fix these rules before any future fit and retain every block, including unsupported, failed, null or negative outcomes. Do not change the cutoff or choose blocks by the 04E switch rates.

An action null would be expected often under the ideal benchmark. A small fitted mean shift with a clear ideal shift on the exact same lists would put a bound on transmission only to the extent that the paired fitted uncertainty is small. A wide paired interval leaves the answer unresolved. If the realized lists themselves produce weak or mixed ideal changes, attribution to fitting is weaker. A table shift that tracks the ideal while the DQN shift does not would point toward architecture-specific approximation, generalization, or learning dynamics. Similar deviations in both learners would leave finite update budget, replay exposure, and bootstrapped target dynamics as plausible explanations. The paired design cannot assign a unique cause among them. An unchanged action alone provides little information about the fitted gap.

## Rebuild the 04E exports

Run at the feature revision from the repository root in the tested Linux CPU environment described in `settings.json` and `docs/github_actions.md`. The runner regenerates 04B inputs using the pinned producer, verifies the saved 04D4 traces and audits the historical controls. It has no training mode. Keep both outputs fresh.

```sh
export MPLBACKEND=Agg MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ruff check --isolated --no-cache scripts/run_cliff_trap_boundary_e.py \
  src/cliff_trap_boundary_e.py src/cliff_trap_boundary_e_inputs.py \
  src/cliff_trap_boundary_e_simulation.py tests/test_cliff_trap_boundary_e.py \
  tests/test_cliff_trap_boundary_e_inputs.py tests/test_cliff_trap_boundary_e_simulation.py
python -m unittest discover -s tests -p 'test_cliff_trap_boundary_e*.py' -v
python -m unittest discover -s tests -v
orchid_04e_scratch=$(mktemp -d)
python -m scripts.run_cliff_trap_boundary_e --output "$orchid_04e_scratch/first"
python -m scripts.run_cliff_trap_boundary_e --output "$orchid_04e_scratch/second"
diff -qr "$orchid_04e_scratch/first" "$orchid_04e_scratch/second"
```

The hypothetical 04E2 fits need a separate implementation and decision. The regeneration command above supplies the archived masks, ordered event keys, model seed and frozen replay hashes for that decision.
