# Saved results

The [local](local/) directory contains the tables used in the main report. In each comparison, gain is the percentage reduction in RMSE relative to the stated control. Positive values favour the model with the added terms. Empty scores indicate a missing regime or an undefined comparison.

| Experiment | Files | Unit of comparison |
| --- | --- | --- |
| [Autonomous swarm](../docs/CLOSED_SWARM.md) | [Figure](simulation/closed/summary.svg) · [Statistics](simulation/closed/statistics.csv) · [Positions](simulation/closed/positions.csv) · [Settings](simulation/closed/settings.json) | One size, model, time window and seed |
| [Translational velocity](../docs/DRIFT_TRANSFER.md) | [Main test](local/drift_transfer/scores.csv) · [One-frame gap](local/drift_transfer/scores_gap.csv) · [Models](local/drift_transfer/models.json) | One stage and one motion regime, cm/s |
| [Spin by robot](../docs/SPIN_TRANSFER.md) | [Summary](local/spin_transfer/summary.csv) · [Errors](local/spin_transfer/scores.csv) · [Laws](local/spin_transfer/laws.json) | One matched ID per train/test pair, rad/s |
| [Shared angular response](../docs/SPIN_TRANSFER.md#one-equation-for-all-robots) | [Scores](local/shared_spin/scores.csv) · [Candidates](local/shared_spin/models.json) | One stage and one motion regime, rad/s |
| [Two and four robots](../docs/SMALL_SWARM.md) | [Summary](local/small/summary.json) · [Errors](local/small/scores.csv) · [Candidates](local/small/scores.json) | One matched ID per test, rad/s |

## Earlier experiments

[Search](search/) contains subset and stochastic fits. [EPDE](epde/) holds older equation searches whose original dependency revision is unknown. [Simulation](simulation/) holds trajectory and contact comparisons. [Fields](fields/) contains stage-level runs under [runs](fields/runs/) and combinations under [combos](fields/combos/). [Viz](viz/) contains trajectory arrays for the viewer. The [path definitions](../rtj/paths.py) resolve these directories relative to the checkout.

Read the saved results without installing EPDE.

```bash
python -m rtj.search.per_robot --summary
python -m rtj.epde.spin --summary
python -m rtj.epde.per_robot --summary
python -m rtj.reports.scoreboard
python -m rtj.reports.viewer --out runs/swarm.html
```

Open `runs/swarm.html` in a browser with network access for Chart.js. To regenerate the velocity figure from its CSV tables, install Matplotlib and run `python -m rtj.reports.transfer --out runs/transfer.svg`.
