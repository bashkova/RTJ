# Transfer from pairs and trios to a larger swarm

We fitted velocity and spin equations twice, first on three recordings of two robots and then on three recordings of three robots. We kept both sets of coefficients fixed for tests with 4, 6, 8, 10, 12, 16, 20, 24, 30 and 40 robots.

[Coefficients and training counts](../results/simulation/transfer/fit.json) · [Velocity errors](../results/simulation/transfer/velocity.csv) · [Simulation statistics](../results/simulation/transfer/simulation.csv) · [Notes in Russian](NOTES.ru.md)

## Local velocity rule

Both fits use the same terms from earlier work. We build time windows within each recording, pool observations by group size and [fit velocity by ordinary least squares](../rtj/simulation/transfer.py). Each robot uses its previous velocity, heading, recent turn and proximity to the wall. The contribution from neighbours is

$$
\sum_{j\ne i,\ r_{ij}<5.357\,\mathrm{cm}}
(a + b\,c_{ij})\,u_{ij}.
$$

Here $r_{ij}$ is the distance between centres, $u_{ij}$ is the unit vector from robot $j$ towards robot $i$, and $c_{ij}$ is the approach speed along that line in cm/s, set to zero for a separating pair. The coefficients $(a,b)$ are $(0.1561,0.4059)$ for pairs and $(0.2814,0.3975)$ for trios. For each training size the control omits both neighbour terms and refits the remaining velocity coefficients.

Adding pair contributions is an assumption. Each entry below counts a robot at one eligible frame. The 12 observations of two neighbours in trios came from just three episodes. This leaves little evidence for a distinct three-body effect. The proximity threshold can include a gap between bodies.

| Neighbours | Training, pairs | Training, trios | Test, 40 robots |
| --- | ---: | ---: | ---: |
| 0 | 16,064 | 23,867 | 36,399 |
| 1 | 322 | 700 | 97,012 |
| 2 | 0 | 12 | 94,179 |
| 3 or more | 0 | 0 | 52,010 |

## Spin near the wall

Only the first pair recording contained usable spin observations near the wall, 121 in total. In an initial simulation with the unrestricted pair fit, spin grew rapidly near the wall. Mean absolute spin over the first 50 seconds with 40 robots reached 48.39 rad/s, compared with 3.79 rad/s in the recording.

After inspecting these simulations, we used constrained least squares for both training sizes. In the update for the next angular velocity, the weights on current spin and its two-second mean must be nonnegative and sum to at most one, both near the wall and away from it. The wall orientation term remains separate. These constraints changed only the pair fit. The simulator applies no clipping to angular velocity. Each fit and its control share the same spin equation.

## One-step prediction

Each prediction uses measured history through the current frame to estimate mean velocity over the next 0.20 s. We score every eligible robot and frame before any geometric correction. The table gives vector RMSE in cm/s for the separate 40-robot recording. Lower values indicate smaller errors.

| Training group | With neighbours | Control | Zero velocity | Previous velocity |
| --- | ---: | ---: | ---: | ---: |
| 2 | 3.074 | 3.351 | 2.994 | 3.850 |
| 3 | 3.066 | 3.394 | 2.994 | 3.850 |

Neighbour terms reduced RMSE by 8.28% for pairs and 9.65% for trios relative to their respective controls. Predicting zero displacement gave a smaller error than either fit. At every tested size from 4 to 30 robots, both fits had lower overall RMSE than all three controls.

## Autonomous simulation

The [simulator](../rtj/simulation/closed.py) starts from two seconds of tracking. Every 0.20 s, all robots update from the same simulated state. Each adds its predicted spin change to its current angular velocity, advances its heading with that new velocity and proposes a displacement using its predicted translational velocity. Subsequent steps use the corrected positions and recompute velocities and neighbours. Neither run adds noise or reads further observations.

Both models limit each centre to a radius of 17.565 cm and split overlap corrections equally between the two disks. The solver allows up to 5,000 iterations per step and requires penetration of at most 0.00001 cm. These constraints act at step endpoints. They do not model impact timing or forces. The control still includes these geometric interactions. Its first step to exceed the earlier 500-iteration limit occurs at 269.4 s with the three-robot fit. We increased the iteration budget while keeping the tolerance unchanged. The first 50 seconds were unaffected.

### First 50 seconds with 40 robots

| Run | Mean speed (cm/s) | Mean absolute spin (rad/s) | With a neighbour | MSD at 10 s (cm²) | Corrected positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Experiment | 2.62 | 3.79 | 86.7% | 4.95 | — |
| Fit on 2 | 1.58 | 3.30 | 78.6% | 1.09 | 36.8% |
| Control, fit on 2 | 1.58 | 3.28 | 87.9% | 1.10 | 52.2% |
| Fit on 3 | 1.66 | 2.70 | 94.3% | 2.05 | 59.5% |
| Control, fit on 3 | 1.64 | 2.76 | 97.6% | 2.12 | 80.7% |

We average the share of robots with at least one neighbour over step endpoints. Mean squared displacement (MSD) averages the squared distance between each robot’s positions ten seconds apart. The correction rate counts proposed positions moved more than 0.00001 cm. Both fits underestimate speed and displacement. [Compare all test sizes](../results/simulation/transfer/summary.svg).

## Recordings and limits

All runs use PWM 20 in a 40 cm arena. The test stages up to 30 robots come from series 3 at 50 Hz. We discard two seconds at each stage. The series shares robots with the training data, and [camera calibration](../data/README.md#growing-swarms) uses stages with 20 to 30 robots. We had already examined the separate 40-robot recording in earlier work. It runs at 25 Hz. We exclude its first 50 seconds for calibration.

Each size has one simulation start. The simulation table covers the first 50 seconds after initialisation. The one-step table uses all eligible frames, with overlapping windows. Swarm size and density change together. These recordings cannot isolate their effects.

## Reproduce

From the repository root, install the dependencies and download the three verified archives.

```bash
python -m pip install -r requirements.txt
python -m rtj.io.sweeps
python -m rtj.simulation.transfer
python -m rtj.reports.closed_view
```

Open `runs/transfer/RTJ_swarm.html` offline to compare **Experiment**, **Fit on 2 robots** and **Fit on 3 robots**. The selector can also show either fit alongside its control. The viewer covers 50 seconds for each sweep stage and 277.8 seconds for 40 robots.

The video shows the experiment and both fits for the first 50 seconds with 40 robots at twice real time. Rendering requires FFmpeg with libx264 and either IBM Plex Sans or DejaVu Sans.

```bash
python -m pip install "Pillow>=9.1"
python -m rtj.reports.closed_video
```

Both exporters read `runs/transfer/traces.npz` by default. The video command writes `runs/transfer/RTJ_N40.mp4`. Use `--input` and `--out` to change the paths.

To regenerate the figure, install Matplotlib and run `python -m rtj.reports.closed_summary`.
