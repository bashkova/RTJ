# RTJ · Robot swarm dynamics

Can a rule fitted on pairs or trios predict the motion of a larger group? We fitted the same equations separately to three recordings of pairs and three of trios. We kept each set of coefficients fixed when testing groups of 4 to 40 robots. The velocity model sums the contributions of nearby robots.

[Recordings and units](data/README.md) · [Results](results/README.md) · [Script migration](docs/MIGRATION.md) · [Method notes in Russian](docs/NOTES.ru.md)

## Transfer to 40 robots

**One step.** Using measured history to predict mean velocity over the next 0.20 s, the fits on pairs and trios gave vector RMSEs of 3.074 and 3.066 cm/s. Both improved on their controls without neighbour terms. Predicting zero displacement gave the smallest error at 2.994 cm/s.

**Autonomous motion.** After two seconds of tracking, each model updates positions and headings on its own. Over the first 50 seconds, mean speed reached 1.58 cm/s for the fit on pairs and 1.66 cm/s for the fit on trios. The recording gave 2.62 cm/s. We constrained the spin coefficients after an initial simulation showed excessive rotation near the wall.

[Method and controls](docs/CLOSED_SWARM.md) · [Coefficients](results/simulation/transfer/fit.json) · [Velocity errors](results/simulation/transfer/velocity.csv) · [Simulation statistics](results/simulation/transfer/simulation.csv)

![Measured and simulated motion across test sizes, with fits on pairs and trios](results/simulation/transfer/summary.svg)

## Compare trajectories

Use Python 3.10 or later from the repository root. The sweep downloader verifies three archives totalling about 41 MB.

```bash
python -m pip install -r requirements.txt
python -m rtj.io.sweeps
python -m rtj.simulation.transfer
python -m rtj.reports.closed_view
```

Open `runs/transfer/RTJ_swarm.html` offline. Choose a test size to compare the recording with both fits. The selector also lets you compare either fit with its control without neighbour terms. The [video instructions](docs/CLOSED_SWARM.md#reproduce) use the same trajectories.

## Related experiments

We tested the spin equations on two recordings of 30 robots. Neighbour terms reduced the EPDE spin error during close encounters for six robots in one test and four in the other. The two groups had no IDs in common. A separate search for one angular rule shared by all robots retained the robot’s own spin history and wall terms.

| Question | Method and findings | Saved output |
| --- | --- | --- |
| How does approach speed affect motion? | [Shared velocity equation](docs/DRIFT_TRANSFER.md) | [Coefficients](results/local/drift_transfer/models.json) · [Errors](results/local/drift_transfer/scores.csv) |
| Do contact terms predict changes in spin? | [Individual and shared spin models](docs/SPIN_TRANSFER.md) | [Per robot](results/local/spin_transfer/scores.csv) · [Shared](results/local/shared_spin/scores.csv) |
| Can a pair predict a group of four? | [The six matched robots](docs/SMALL_SWARM.md) | [Equations](results/local/small/scores.csv) |
| What changes with the arena diameter? | [Spin at 40 robots](docs/LOCAL_SPIN.md) | [PWM 10](results/local/local_spin_N40_PWM10_D40_to_D41.csv) · [PWM 20](results/local/local_spin_N40_PWM20_D40_to_D41.csv) |

## Spin of one robot

This example uses recordings included in the repository. It fits robot 45 in the 40 cm arena and tests it in the 41 cm arena at the same motor setting.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m rtj.local.run_spin --train N40_PWM20_D40 --test N40_PWM20_D41 --robot 45 --out runs/id45.json
```

Use `--robot all` for one fit per common ID. For your own measurements, see the [NPZ format](docs/LOCAL_SPIN.md#notebook-input).

## Other transfer experiments

The following commands reproduce the earlier velocity and spin studies.

```bash
python -m rtj.io.sweeps
python -m rtj.local.drift_transfer --out runs/drift
python -m rtj.local.shared_spin --out runs/shared
python -m rtj.local.spin_transfer --out runs/individual
```

To repeat the equation search, install the pinned [EPDE revision](requirements-epde.txt) with Git available. The [spin protocol](docs/SPIN_TRANSFER.md#reproduce) gives the environment and seeds for the published tables.

```bash
python -m pip install -r requirements-epde.txt
python -m rtj.local.small --epde --out runs/small
python -m rtj.local.spin_transfer --epde --workers 4 --out runs/epde
```

## Source map

| Package | Contents |
| --- | --- |
| [rtj/io](rtj/io/) | Tracking files, calibration and sweep archives |
| [rtj/local](rtj/local/) | Contact geometry, angular response and translational velocity |
| [rtj/epde](rtj/epde/) · [rtj/search](rtj/search/) | Equation discovery, subset selection and stochastic models |
| [rtj/simulation](rtj/simulation/) · [rtj/fields](rtj/fields/) | Agent simulations, density and polarisation fields |
| [rtj/reports](rtj/reports/) | Tables, figures and trajectory viewer |

New runs go under `runs/`. Some older programs write to [results](results/README.md) directly. Check their output paths before reproducing archived experiments.

[Licence](LICENSE.txt)
