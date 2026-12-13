# 04D4 paired catastrophe penalties

The original constant −10 study remains primary. This secondary mechanism check
uses the ten archived 04D3 low-hazard Arm A blocks at \(p=.005\). The 04D3
comparison motivated an intervention on rewards while leaving standard Double
DQN and the online acting policy in place.

## Frozen design

The inputs are the 04D3 dataset records for base blocks 0–9. Each has 3,200
hazard rows and 800 rows per other active state-action pair. Rebuild through
`src.cliff_trap_boundary_c_inputs.replay`. Match the compact 04D3 baselines by
`job_id`. The pinned 04D3 result is `b70b9da1338792179b0c50fa1878df5393774c85`.
The protocol and compact prediction SHA-256 checks, original run index,
verified source inventory, replay hashes and original model initialization
must pass before training.

Each block is fit for 3,000 updates at each of the four combinations of Huber
cutoff 1 or 64 and constant catastrophe loss magnitude 10 or 40. Exactly 40
production fits use 120,000 updates. Ten are traced baseline reproductions
and thirty are new. The intervention changes only terminal catastrophe rewards
on a dtype-preserving copy. The network, target update, frozen priors, Adam,
global clipping, batch size, masks, and minibatch indices follow 04D3.
Use one CPU thread per worker, deterministic algorithms and at most 12 workers.
A disjoint development fixture may be fit before the study. Cutoff 20 and the
mean-return backup are analytic controls. Their ideal Q arrays and the
expected-return oracle enter the analysis only.

## Outcomes and equality

For each Huber 1 block the prespecified outcome is finite bitwise equality
through all 3,000 measured paired updates of raw and post-clip parameter
gradients, online parameters, every Adam tensor and step, target parameters,
fixed parameters and online and target predictions. This requires verified
inputs and at least one measured masked-in catastrophe. Record equality of
active pre-reduction derivatives and of weighted contributions separately.
Use stable parameter names and compare shape, dtype and contiguous bytes.
Record numerical equality, signed-zero differences, maximum absolute
differences and first mismatches independently. Scalar losses, input rewards
and diagnostic counters are excluded from state equality. Missing and
nonfinite evidence leave the strict outcome unmet, and every block remains
in the table. The baseline archive parity check has its own result.

Record every active catastrophe exposure, distinguish repeats from distinct
rows, and report each head's first exposure and first saturation violation.
For the C=10 trajectory use the minimum \(q+10-d\) and the sufficient real
penalty lower bound \(max(0,max(d-q))\) over exposed entries. Use \(q+20/3-d\)
as a diagnostic calculation only. With an empty exposure set the bound is
zero by vacuity and the minimum margin is undefined. Equality at a kink
counts as saturated in the relevant direction. Summarize the wider control's
maximum active residual, quadratic fraction, clipping and first divergence
through Adam. A mismatch is a result. Completed or partially completed atomic
receipts are retained and checked on resume.

A fitted policy averages Q in float32 before first argmax, giving safe on
exact ties. Support counts heads whose first argmax agrees with the ensemble
action. The 04D3 ideal start tolerance remains \(10^{-10}\) on float64
averages of masked Q values. Whole-policy loss is the optimal discounted
start value minus the evaluated policy's discounted start value in its
own game. Keep the four active actions, including downstream choices. The
target policy is hypothetical. Score the old baseline online and target
policies again at 40 as fixed policies. Use block-level descriptive counts
and paired differences with no confirmatory p-values.

## Commands

Run from a clean 04D4 checkout in the matching 04D3 environment. The default
result root is `results/cliff_trap_boundary/04D4_v1`.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ruff check --isolated --no-cache scripts/*_d4.py src/cliff_trap_boundary_d4_*.py tests/test_cliff_trap_boundary_d4_*.py
python -m unittest discover -s tests -p 'test_cliff_trap_boundary_d4_*.py' -v
python -m unittest discover -s tests -v
python -m scripts.run_cliff_trap_boundary_d4 dry-run
orchid_d4_scratch="$(mktemp -d)"
python -m scripts.run_cliff_trap_boundary_d4 smoke --root "$orchid_d4_scratch/smoke"
python -m scripts.run_cliff_trap_boundary_d4 freeze --root "$orchid_d4_scratch/frozen"
```

Copy the frozen members into the 04D4 result root and commit the plan,
settings, tests and implementation. Use the full SHA of that commit.

```bash
python -m scripts.run_cliff_trap_boundary_d4 train --freeze-commit "$orchid_d4_freeze_sha" --workers 8
python -m scripts.run_cliff_trap_boundary_d4 analyze --output "$orchid_d4_scratch/analysis"
python -m scripts.run_cliff_trap_boundary_d4 analyze --root "$orchid_d4_compact_copy" \
  --output "$orchid_d4_scratch/rebuilt" --compare "$orchid_d4_scratch/analysis"
python -m scripts.package_cliff_trap_boundary_d4 --root results/cliff_trap_boundary/04D4_v1 \
  --github-status "$orchid_d4_github_status" --output "$orchid_d4_review"
```
