# 04D3 protocol and commands

04D3 tests the exploratory observation from 04D2 on fresh replay datasets.
The primary 04D comparison between loss cutoffs on the acting network remains
separate. The online network chooses actions in standard Double DQN. The
target network evaluates the online heads' chosen next actions during training.
It receives a 5% parameter update after each optimizer step. Scoring it as a
policy is hypothetical. Agreement is the number of heads that support the
selected action.

## Design and interpretation

- Standard arm A uses 40 independently generated high-risk blocks at .020
  and a paired .005 dataset for each of the first ten. Huber 1 and Huber 20
  share the frozen data, masks, batches, starting trainable weights and
  priors within a dataset. Cross-hazard pairs share the same hazard uniforms,
  mask draws, row order, starting models and replay schedule. Both outcomes of
  an identical realized pair are retained. There are 100 standard fits.
- Direct arm D uses the first 20 high-risk datasets with Huber 1. It fits the
  same heads from the same initialization with the same optimizer, masks and
  sampled batches. Each active label is the matching head's solved empirical
  clipped-TD fixed point. The model fits total Q including its frozen prior.
  Detached labels are held fixed throughout. Only online trainable parameters
  receive gradients. Target updates serve only as diagnostics.
- Each fit has 3,000 completed optimizer steps. Both networks save active Q
  at 750, 1,000 and 3,000 after both updates. The final 500 post-update starts
  cover steps 2,501 through 3,000. The online start-output EMA starts at step
  zero and gives the newest Q weight .05. The lagged readout at step s uses
  the online Q from step s−19. Both use the same all-state forward as the
  official saved predictions and remain outside training. Parameter averages,
  output averages and delayed outputs can differ.
- Average the fitted head values in saved float32 and choose by first argmax
  with safe on exact ties. A head vote also breaks exact ties in favor of safe.
  Measure support for the selected action even when five heads vote each way.
  Empirical ideal choices use the separate float64 tolerance of 1e−10. An
  unsupported empirical head is undefined. An unsupported D fit is explicit
  and outside the paired D metrics. Its A fit remains. A missing or damaged
  standard fit blocks the primary analysis until retried on the frozen inputs.
- Score the four-state policies using the true game through linear solves
  over all 16 deterministic policies. True hazard probability supplies only
  outcomes and evaluation. Joint wrong-and-covered rates use all eligible
  blocks as the denominator. Conditional errors use covered blocks and stay
  undefined at zero coverage. Apply both the 10 and at-least-9 vote thresholds.
- The single primary contrast is target minus online wrong unanimity on the
  40 standard Huber 1 high-risk blocks at step 3,000. Apply a two-sided exact
  McNemar test with alpha .05 and p=1 without discordance. Use the 20,000
  percentile whole-block resamples and bootstrap seed in the frozen protocol.
  Show the paired 2×2 and Clopper–Pearson marginal 95% intervals. A collapsed
  percentile interval is accompanied by the 04C conservative discordance
  bound based on two 97.5% exact intervals.
- Secondary endpoint contrasts decompose total unanimity into wrong and
  correct unanimity and compare Huber 1 with Huber 20 within the same 40
  blocks. Cross-hazard contrasts use only the ten paired IDs. Window summaries
  use the fraction wrong or wrong and unanimous, flips per adjacent update,
  average support, across-head gap spread and head-gap error. The block is
  the resampling unit for each summary and contrast. A/D compares online gap
  errors, active Q errors and policy scores on all defined pairs at step 3,000
  and start summaries over the final window. It changes the labels and the
  objective together. It cannot isolate a single mechanism.
- Keep production, development, and analysis seed namespaces disjoint. Keep
  all fresh blocks and transition outcomes. The exact planning scenarios are
  illustrative. Use the saved count, code and settings hashes to verify the
  study. The separate pre-training revision receipt records a local prospective
  commit. It does not establish an independent public preregistration.

## Reproduce from the checkout

The canonical result is under `results/cliff_trap_boundary/04D3_v1`. Run
the commands from the repository root in the archived numerical environment.
The runner sets one BLAS thread per worker and applies deterministic PyTorch
settings. The smoke namespace uses its own seeds and a short budget.

```bash
python -m scripts.run_cliff_trap_boundary_d3 dry-run
python -m unittest discover -s tests -p 'test_cliff_trap_boundary_d3*.py' -v
python -m unittest discover -s tests -v
ruff check --isolated --no-cache scripts/*cliff_trap_boundary_d3.py src/cliff_trap_boundary_d3*.py tests/test_cliff_trap_boundary_d3*.py
python -m scripts.run_cliff_trap_boundary_d3 historical-parity
python -m scripts.run_cliff_trap_boundary_d3 freeze --smoke --root /tmp/orchid-d3-smoke-new
python -m scripts.run_cliff_trap_boundary_d3 train --root /tmp/orchid-d3-smoke-new --workers 2
```

The production freeze command runs on a fresh result directory. The study
runner verifies the protocol, its frozen files, the actual source and the same
ancestor commit on resume. Run training with the full pre-training commit from
`PRE_TRAINING_REVISION.json`. Failed or damaged shards are preserved in
`diagnostics/` and retried on the original inputs.

```bash
python -m scripts.run_cliff_trap_boundary_d3 freeze
python -m scripts.run_cliff_trap_boundary_d3 train --freeze-commit "$orchid_freeze_revision" --workers 8
python -m scripts.run_cliff_trap_boundary_d3 analyze
python -m scripts.run_cliff_trap_boundary_d3 analyze --output /tmp/orchid-d3-regenerated --compare results/cliff_trap_boundary/04D3_v1/analysis
python -m scripts.run_cliff_trap_boundary_d3 package --github-status /tmp/orchid-d3-github.json
```

For analysis alone, use the committed predictions, forecasts and protocol.
For the first 20 A/D pairs, consult `analysis/reuse_manifest.json` and the
job index. The manifest provides the archived labels, seed and input identities.
See the saved results note for the finite-budget findings and next-study decision.
