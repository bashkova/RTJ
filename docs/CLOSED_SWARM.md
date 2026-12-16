# Transfer from three robots to a larger swarm

We fitted one velocity equation and one spin equation to three recordings of three robots each. We then held the coefficients fixed and tested groups of 4, 6, 8, 10, 12, 16, 20, 24, 30 and 40 robots. The [reference fit](DRIFT_TRANSFER.md) uses 16 robots from the first series.

[Coefficients and training counts](../results/simulation/transfer/fit.json) · [Velocity errors](../results/simulation/transfer/velocity.csv) · [Simulation statistics](../results/simulation/transfer/simulation.csv) · [Notes in Russian](NOTES.ru.md)

## What the model learns

We kept the terms from the 16-robot equations and [estimated their coefficients](../rtj/simulation/transfer.py) by ordinary least squares on the three-robot recordings. The 40-robot recording had already been examined in the earlier study. We build time windows within each recording before pooling the observations. Each robot uses its previous velocity, heading, recent turn and proximity to the wall. The **pair model** adds a velocity contribution from each neighbour within 5.357 cm, measured between centres. For the three-robot fit the sum is

$$
\sum_{j\ne i,\ r_{ij}<5.357\,\mathrm{cm}}
(0.2814 + 0.3975\,c_{ij})\,u_{ij}.
$$

Here $r_{ij}$ is the distance between centres, $u_{ij}$ is the unit vector from robot $j$ towards robot $i$, and $c_{ij}$ is their approach speed in cm/s along that line, clipped at zero. The [control](../rtj/local/drift_transfer.py) refits the remaining velocity terms on the same recordings. Both use the same [spin equation](SPIN_TRANSFER.md#one-equation-for-all-robots), which depends on recent rotation and the wall.

Adding pair contributions is a modelling assumption. Count each robot at each eligible frame once. The last row shows how often the sum must accommodate two or more neighbours.

| Number of neighbours | Training, 3 robots | Test, 40 robots |
| --- | ---: | ---: |
| 0 | 23,867 | 36,399 |
| 1 | 700 | 97,012 |
| 2 or more | 12 (0.049%) | 146,189 (52.29%) |

The 12 training observations came from three short episodes. They offer little evidence about interactions specific to a group of three. A pair within the distance threshold can still have a gap between the bodies.

## One-step prediction

Each prediction uses measured history through the current frame to estimate mean velocity over the next 0.20 s. We score every eligible robot and frame before any geometric correction. The table gives vector RMSE in cm/s for the separate 40-robot recording. Lower values indicate smaller errors.

| Training group | Pair model | Control | Zero velocity | Previous velocity |
| --- | ---: | ---: | ---: | ---: |
| 3 | 3.066 | 3.394 | 2.994 | 3.850 |
| 16 | 2.880 | 3.191 | 2.994 | 3.850 |

For the three-robot fit, pair terms reduced RMSE by 9.65% relative to the refitted control. Predicting zero displacement still gave a smaller error. At each tested stage from 4 to 30 robots, the three-robot fit had lower overall RMSE than all three controls.

## Autonomous simulation

The [simulator](../rtj/simulation/closed.py) starts from two seconds of tracking. Every 0.20 s, all robots update from the same simulated state. Each adds its predicted spin change to its current angular velocity, advances its heading with that new velocity and proposes a displacement using its predicted translational velocity. Subsequent steps use the corrected positions and recompute velocities and neighbours. Neither run adds noise or reads further observations.

Both models limit each centre to a radius of 17.565 cm and split overlap corrections equally between the two disks. The solver allows up to 5,000 iterations per step and requires penetration of at most 0.00001 cm. These constraints act at step endpoints. They do not model impact timing or forces. The control still includes these geometric interactions. Its first step to exceed the earlier 500-iteration limit occurs at 269.4 s with the three-robot fit. We increased the iteration budget while keeping the tolerance unchanged. The first 50 seconds were unaffected.

### First 50 seconds with 40 robots

| Run | Mean speed (cm/s) | Mean absolute spin (rad/s) | With a neighbour | MSD at 10 s (cm²) | Corrected positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Experiment | 2.62 | 3.79 | 86.7% | 4.95 | — |
| Pair model, fit on 3 | 1.66 | 2.70 | 94.3% | 2.05 | 59.5% |
| Control, fit on 3 | 1.64 | 2.76 | 97.6% | 2.12 | 80.7% |
| Pair model, fit on 16 | 1.25 | 3.33 | 84.3% | 0.68 | 18.5% |
| Control, fit on 16 | 1.09 | 3.32 | 97.5% | 0.54 | 58.0% |

We average the share of robots with at least one neighbour over step endpoints. Mean squared displacement (MSD) averages the squared distance between each robot’s positions ten seconds apart. The correction rate counts proposed positions moved more than 0.00001 cm. Both pair models underestimate speed and displacement. The 16-robot fit has the lowest one-step error and the smaller ten-second MSD of the two.

## Recordings and limits

All runs use PWM 20 in a 40 cm arena. The stages up to 30 robots come from series 3 at 50 Hz. We discard two seconds at each stage. The series shares robots with the training data, and [camera calibration](../data/README.md#growing-swarms) uses stages with 20 to 30 robots. The separate 40-robot recording runs at 25 Hz. We exclude its first 50 seconds for calibration.

Each size has one simulation start. The simulation table covers the first 50 seconds after initialisation. The one-step table uses all eligible frames, with overlapping windows. Swarm size and density change together. These recordings cannot isolate their effects.

## Reproduce

From the repository root, install the dependencies and download the three verified archives.

```bash
python -m pip install -r requirements.txt
python -m rtj.io.sweeps
python -m rtj.simulation.transfer
python -m rtj.reports.closed_view
```

Open `runs/transfer/RTJ_swarm.html` offline to compare **Experiment**, **Pair model** and **Control**. Switch between fits on 3 and 16 robots and choose a test size. The viewer covers 50 seconds for each sweep stage and 277.8 seconds for 40 robots.

The video shows the first 50 seconds with 40 robots at twice real time. Rendering requires FFmpeg with libx264 and either IBM Plex Sans or DejaVu Sans.

```bash
python -m pip install "Pillow>=9.1"
python -m rtj.reports.closed_video
python -m rtj.reports.closed_video --fit 16 --out runs/transfer/RTJ_N40_fit16.mp4
```

Both exporters read `runs/transfer/traces.npz` by default. The first video command writes `runs/transfer/RTJ_N40.mp4` using the three-robot fit. Use `--input` and `--out` to change the paths.

## Earlier noise experiments

The [earlier runs](../results/simulation/closed/statistics.csv) explored adding sampled training residuals to the 16-robot fit. Residuals include tracking errors and unresolved motion. We tried block sampling and a fixed spin reference after inspecting the simulations. These exploratory variants remain separate from the viewer and video.

[Run settings](../results/simulation/closed/settings.json) · [Position errors](../results/simulation/closed/positions.csv) · [Summary figure](../results/simulation/closed/summary.svg)

```bash
python -m rtj.simulation.run_closed --workers 4 --out runs/closed
python -m pip install matplotlib
python -m rtj.reports.closed_summary --input runs/closed/statistics.csv --out runs/closed/summary.svg
```
