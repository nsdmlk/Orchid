# Cliff-Trap: Stage 2 protocol

Cliff-Trap audits confidence in the **risk-neutral optimal action** when a rare
negative reward may not yet have been observed. It is a custom benchmark, not
an implementation of the standard grid-world CliffWalking task.

## Environment

There are L active corridor states (0 through L−1), two actions, and one absorbing
terminal trap (state L). The initial state is 0.

| Location | Action 0: safe | Action 1: advance |
|---|---|---|
| 0 through L−2 | Reward s; return to 0 | Reward 0; move to next corridor state |
| L−1 | Reward s; return to 0 | With probability 1−p: reward b and return to 0; otherwise reward −C and enter the terminal trap |
| Trap L | Reward 0; remain terminal | Reward 0; remain terminal |

The objective is discounted return until a catastrophe. Safe behavior may
continue indefinitely. Training resets after a catastrophe or `max_steps`;
the time limit is a data-collection truncation and **does not** zero the TD
bootstrap. Environment transitions only mark genuine catastrophes as terminal.

Only the final risky action has reward noise. Every safe action and preceding
corridor transition is deterministic. The catastrophe event jointly determines
the reward and next state; it is sampled once, not independently for each.

The last risky action has expected reward

\[
R(L-1,1)=(1-p)b-p\mathbb E[C].
\]

Two conditional catastrophe-loss distributions are supported:

* `constant`: C=μ, a bounded rare-event control.
* `pareto`: C=x_min(1+X), where X has the NumPy Pareto/Lomax law,
  x_min=μ(α−1)/α and α>2. Thus C is type-I Pareto with mean μ and finite
  variance μ²/[α(α−2)]. It has a genuinely unbounded heavy tail.

Both controls have identical P, expected rewards and oracle Q*. **They have
different reward variances.** A difference between them cannot on its own be
attributed purely to tail shape; this protocol does not claim variance matching.

Defaults: L=4, γ=.95, s=.2, b=1, μ=10, α=3. With p=.005 the optimal start
action is advance; with p=.02 it is safe. The label is about the start state:
later corridor states can still favor advancing in the safe-at-start variant.
Changing L, γ or rewards requires recomputing these labels.

For an always-advance policy, its start value has the analytic form

\[
V_{advance}(0)=\frac{\gamma^{L-1}[(1-p)b-p\mu]}{1-(1-p)\gamma^L}.
\]

The always-safe value is s/(1−γ). The oracle itself considers all policies,
including those which abandon the risky route partway through.

## Experiment grid and commands

`configs/cliff_trap.yaml` uses the JSON-compatible subset of YAML so the runner
can parse it with the Python standard library. Edit it using JSON syntax.
The manifest stores the resolved configuration and full per-run agent settings.

Default grid: 2 probabilities × 2 loss distributions × 2 TD losses (Huber/MSE)
× 2 exploration modes (passive/Thompson) × 10 seeds = **160 runs**. Each has
1,000 episodes with a 30-step time limit and six evaluation checkpoints.

Run from the repository root, after installing `requirements.txt`:

```bash
python -m unittest discover -s tests -v
python -m scripts.run_cliff_trap --dry-run
python -m scripts.run_cliff_trap --smoke --output results/cliff_trap_smoke
python -m scripts.run_cliff_trap --pilot --output results/cliff_trap_pilot
python -m scripts.run_cliff_trap --workers 2 --output results/cliff_trap_full
```

`--smoke`: one seed, four episodes, all 16 conditions. `--pilot`: three seeds,
200 episodes, checkpoints 50/100/200, **48 runs**. These modes keep the network
architecture unchanged. The full protocol requires no budget flag. The runner
refuses to overwrite an existing output directory.

Catastrophes shorten episodes, so equal episode budgets need not imply equal
interaction budgets. Use `total_steps` as well as episode number for comparisons.
The manifest records separate agent and environment seeds. This separates the
streams, but changing the reward sampler or policy can change later environment
draws; paired seeds do not imply identical trajectories across conditions.

## Saved evidence

* `manifest.json`: resolved grid, full agent settings, Python/NumPy/PyTorch versions,
  source-content hash, git HEAD at launch, and successfully completed runs.
  The source hash covers the listed implementation files and identifies code even
  when the run precedes its commit; the resolved configuration is stored separately.
* `metrics.csv`: atomically rewritten after each completed run. It contains the
  existing calibration metrics plus start action/confidence/correctness, start
  action regret, exact greedy policy value loss, catastrophe count, hazard-exposure
  count and first-catastrophe step (`-1` means none observed).
* One `<run_id>.npz` per run: atomically updated at every evaluation checkpoint,
  containing all recorded Q samples, visit/event counts, oracle arrays, chosen
  actions, correctness, margins, regret and greedy occupancy/value arrays.
  Read using `np.load(path, allow_pickle=False)`; the time axis follows `episode`.

These are **audit snapshots**, not resumable optimizer/replay checkpoints.
Completed runs and already-written audit snapshots survive a later job failure;
there is currently no automatic resume.

Terminal states are excluded from confidence evaluation. `uniform` weights the
active states equally. `occupancy_greedy_active` is discounted occupancy of the
mean-Q greedy policy, renormalized over active states; it is neither behavior
visitation nor Thompson occupancy. `visit_counts` records actual training visits.

`policy_value_loss` is calculated independently as d0ᵀ(V*−V_greedy), using a
linear solve and zero continuation from the trap. It is not inferred from the
renormalized active-state occupancy. Legacy `(1−γ)`-scaled regret columns remain
for schema compatibility; they are not claimed to isolate the horizon effect.

## Hypotheses and limits

The primary hypothesis is that agreement can precede discovery of a rare loss,
leading to confident selection of a suboptimal start action. Inspect confidence,
correctness and regret together with hazard exposures and catastrophe counts.
Also check the low-p variant: reflexively avoiding the risky path is not always
optimal. Report coverage alongside OER, and retain per-seed outcomes.

The existing agent is Bootstrapped DQN with priors. Bayesian, MC Dropout,
ensemble QR-DQN and post-hoc calibration remain separate Stage 2 tasks. This
environment supplies a controlled event mechanism, not an automatic proof that
epistemic and aleatoric uncertainty have been separated. A pilot is a diagnostic
run, not sufficient evidence for a general claim about either loss or exploration.
