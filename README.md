# RTJ · Robot swarm dynamics

RTJ studies how nearby robots and the arena wall affect motion. The recordings contain the position and heading of each robot. We use them to predict two quantities over 0.20 seconds, **the next translational velocity** and **the change in angular speed**.

[Recordings and units](data/README.md) · [Results](results/README.md) · [Script migration](docs/MIGRATION.md) · [Method notes in Russian](docs/NOTES.ru.md)

## Which local rule transfers?

A velocity model fitted to **16 robots** uses each neighbour’s direction and approach speed. We kept its coefficients fixed across two more experimental series and a separate recording of 40 robots. At 40 robots the neighbour terms reduced velocity RMSE from **3.191 to 2.880 cm/s**. The control used the same motion and wall features, with its own fitted coefficients.

![Velocity error reductions across swarm sizes. At 40 robots the gain was 9.74% overall and 11.16% during close encounters.](results/local/drift_transfer/transfer.svg)

The spin experiments gave a different result. At 30 robots, each robot had two test recordings. Neighbour terms reduced the EPDE spin error during close encounters for six robots in one test and four in the other. The two groups had no IDs in common. A separate search for one angular rule shared by all robots retained the robot’s own spin history and wall terms.

| Question | Method and findings | Saved output |
| --- | --- | --- |
| How does approach speed affect motion? | [Shared velocity equation](docs/DRIFT_TRANSFER.md) | [Coefficients](results/local/drift_transfer/models.json) · [Errors](results/local/drift_transfer/scores.csv) |
| Do contact terms predict changes in spin? | [Individual and shared spin models](docs/SPIN_TRANSFER.md) | [Per robot](results/local/spin_transfer/scores.csv) · [Shared](results/local/shared_spin/scores.csv) |
| Can a pair predict a group of four? | [The six matched robots](docs/SMALL_SWARM.md) | [Equations](results/local/small/scores.csv) |
| What changes with the arena diameter? | [Spin at 40 robots](docs/LOCAL_SPIN.md) | [PWM 10](results/local/local_spin_N40_PWM10_D40_to_D41.csv) · [PWM 20](results/local/local_spin_N40_PWM20_D40_to_D41.csv) |

## Can the robots move on their own?

The [autonomous simulation](docs/CLOSED_SWARM.md) starts from two seconds of tracking and updates every robot together. At 40 robots, the deterministic model predicts a mean speed of 1.25 cm/s over the next 50 seconds. The recording gives 2.62 cm/s. Sampling two-second blocks of training residuals in arena coordinates raises the simulated speed to 2.26 cm/s, but the robots still travel too far over ten seconds.

![Speed, proximity and displacement in nine swarm sizes](results/simulation/closed/summary.svg)

[Compare the models](docs/CLOSED_SWARM.md#reproduce) · [Collective statistics](results/simulation/closed/statistics.csv) · [Position errors](results/simulation/closed/positions.csv)

## Run one experiment

Use Python 3.10 or later from the repository root. The first example uses recordings included in the repository. It fits robot 45 on the 40 cm arena and tests it on the 41 cm arena at the same motor setting.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m rtj.local.run_spin --train N40_PWM20_D40 --test N40_PWM20_D41 --robot 45 --out runs/id45.json
```

Use `--robot all` for one fit per common ID. For your own measurements, see the [NPZ format](docs/LOCAL_SPIN.md#notebook-input).

## Reproduce the transfer experiments

Download three verified archives, about 41 MB in total. The following commands fit the velocity model, the shared spin model and the individual spin baselines.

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
