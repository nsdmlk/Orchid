# Cliff-Trap research archive

The experiment directories retain the protocols, seed and run indexes, reports, and compact numerical data needed to check the published results. The original pilot and Task 01 fixed replay are part of the branch history.

| Study | Published archive |
| --- | --- |
| Counting reference | [Task 02 report](../results/counting_reference/cliff_trap_v1/README.md) |
| Online cutoff confirmation | [Task 03 protocol](../results/confirmation/cliff_trap_v1/PROTOCOL.md) and [analysis](../results/confirmation/cliff_trap_v1/analysis/README.md) |
| Ideal boundary and archive audit | [04A technical note](../results/cliff_trap_boundary/04A_v1/NOTE.md) |
| Paired cutoff sweeps | [04B research note](../results/cliff_trap_boundary/04B_v1/NOTE.md) |
| Exploratory pairing audit | [04B2 report](../results/cliff_trap_boundary/04B2_v1/README.md) |
| Head evidence and wrong unanimity | [04C handoff](../results/cliff_trap_boundary/04C_v1/README.md) |

The Task 03 archive includes the 260 panel-root prediction arrays, metrics, completion markers, and all six reserved inference model/configuration pairs with the replay audit payloads required by the inference verifier. The 04B and 04C measurement shards contain saved predictions, counts and hashes used by their audit commands. Run saved-data analyses against those archives. Use a fresh results directory for a new training execution.

## Local research files

These generated files remain in the original checkout. Their paths are ignored so that later staging does not add redundant payloads.

| Local paths | Contents |
| --- | --- |
| `results/confirmation/cliff_trap_v1/*/shards/*/` | 508 duplicate per-run CSV, NPZ, model and model-metadata files. The panel-root copies, small shard completion markers, and the six reserved verification shards are published. Resuming the original runner in place uses the local payloads. |
| `results/confirmation/cliff_trap_v1_smoke/` and `results/confirmation/cliff_trap_v1_runner_smoke/` | 167 smoke-run artifacts used to verify the runner and resume behavior. Smoke commands are recorded in the Task 03 protocol and its runner. |
| `results/cliff_trap_boundary/04B_v1/inputs_04E/` | 30 generated replay bundles. The 04B protocol records their seeds and hashes. Recreate them with `python -m scripts.run_cliff_trap_boundary_b freeze --output results/cliff_trap_boundary/04B_regenerated`. Compare the regenerated data and schedule hashes to `standard_inputs_04E` in the archived protocol. |
| `results/cliff_trap_boundary/04C_review_v1/` | The review ZIP and its verification sidecar. The original ZIP is 1,349,073 bytes with SHA-256 `7235d81745462602fef173281a4141c23a36f9bd4cf8a122257e962358dc2bf9`. Build a review from the published files with `python -m scripts.package_cliff_trap_boundary_c --results results/cliff_trap_boundary/04C_v1 --review results/cliff_trap_boundary/04C_review_regenerated`. |
