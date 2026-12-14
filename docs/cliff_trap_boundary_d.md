# 04D constant-loss evidence audit

04D reconstructs saved decisions, exposure and expected return without fitting a
model. The primary comparison retains all 20 independent 04C high-risk blocks,
3,200 unique hazard visits per dataset and the 3,000-update checkpoint. The
continuation comparison uses only blocks with both checkpoints. Agreement is the
share of heads supporting the action chosen by the mean saved Q table.

Run from the repository root with the archived experiment dependencies installed.

```bash
python -m unittest discover -s tests -v
python -m scripts.run_cliff_trap_boundary_d --output results/cliff_trap_boundary/04D_v1
python -m scripts.run_cliff_trap_boundary_d --output results/cliff_trap_boundary/04D_regenerated --compare-tables results/cliff_trap_boundary/04D_v1
```

Use a fresh output path for every run. Supply explicit archive roots with
`--pilot`, `--fixed`, `--counting`, `--confirmation`, `--04a`, `--04b`,
`--04b2` and `--04c`. The command verifies the run identities before scoring
and reports any cases where historical summary tables supplied evidence.

The [04D note](../results/cliff_trap_boundary/04D_v1/NOTE.md) gives the decisions
and limitations. The [figure map](../results/cliff_trap_boundary/04D_v1/panel_sources.csv)
identifies every plotted series and its original units. Source, input and output
hashes accompany the tables. The original protocols and analysis amendments
remain in their study directories.
