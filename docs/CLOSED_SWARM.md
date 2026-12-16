# Can the local rules reproduce a swarm?

Each run starts with two seconds of tracked motion. From then on, the robots move and turn using their own simulated states. Their neighbours change as the simulation advances. We compare these runs with the recordings on the same 0.20 s grid.

[Statistics by run](../results/simulation/closed/statistics.csv) · [Position errors](../results/simulation/closed/positions.csv) · [Settings and coefficients](../results/simulation/closed/settings.json) · [Notes in Russian](NOTES.ru.md)

## From a velocity forecast to a trajectory

We took the [velocity rule](DRIFT_TRANSFER.md) and [change in spin](SPIN_TRANSFER.md#one-equation-for-all-robots) fitted on sweep 1 at 16 robots. Sweep 2 at 16 robots supplied the angular model selection data. The angular equation uses recent spin, a two-second mean and wall terms. Neighbours enter the velocity equation.

At step $k$ every robot uses the same snapshot of the swarm. Let $F_i$ and $G_i$ be the two fitted predictions, $H=0.20$ s and $P$ the geometric correction applied to all centres together. With optional residuals $\xi^v$ and $\xi^\omega$, the [update](../rtj/simulation/closed.py) is

$$
\begin{aligned}
m_{i,k} &= (\theta_{i,k}-\theta_{i,k-10})/(10H), \\
\omega_{i,k+1} &= \omega_{i,k} + G_i(\omega_{i,k},m_{i,k},W_{i,k},\psi_{i,k}) + \xi^\omega_{i,k}, \\
\theta_{i,k+1} &= \theta_{i,k}+ H\omega_{i,k+1}, \\
p_{k+1} &= P\big(p_k+H(F_k+\xi^v_k)\big), \\
v_{i,k+1} &= (p_{i,k+1}-p_{i,k})/H .
\end{aligned}
$$

The initial speed vector comes from the last 0.20 s displacement. We initialise spin with a straight-line fit to the last 10 angle samples at 50 Hz or 5 at 25 Hz. The angular target is a **change in speed** in rad/s, so it enters the update directly. Integrating the new slope as a constant over one step is an approximation. This is a discrete system with memory.

All models share the same disk constraints. We clip centres to a radius of 17.565 cm and split each overlap correction equally between the two disks. Iteration stops when the maximum penetration is at most 0.00001 cm or fails after 500 iterations. The initial tracked positions are left intact. The constraints apply at step endpoints and do not resolve impact times or forces. We record how often and how far they move a proposed endpoint.

## What the controls change

| Label in CSV | Motion and residuals |
| --- | --- |
| `local` | Both fitted rules, zero residuals |
| `base` | Refit velocity without the two neighbour terms, same spin and constraints |
| `fixed` | Local velocity with spin held at each robot's initial two-second mean |
| `noisy`, `noisy_base` | Same random draws for the two velocity models, independent across robots and steps, expressed in the moving body frame |
| `body_block` | Ten consecutive residuals from one training robot, expressed in the moving body frame |
| `arena_iid`, `arena_block` | Residuals in arena coordinates, rotated by one random angle per draw or per two-second block |
| `anchored` | Same draws as `arena_block`. Replace the rolling mean in the angular equation by the initial two-second mean. Spin still responds to the wall and to residuals |

The residual pool contains 42,256 aligned triples from the 16-robot fit stage. We centre the two components of the velocity error and the angular error and sample them jointly. Consecutive entries in a block are 10 camera frames apart. Residuals include tracking errors and unresolved motion. Treating them as process noise is an exploratory assumption. The block and fixed-reference variants were examined after looking at rollout errors.

## Test recordings

We use PWM 20 and a 40 cm arena throughout. In [sweep 3](../data/README.md), we discard the first two seconds of each stage, initialise for two seconds and score the next 50 seconds. The published camera calibration uses positions from stages with 20 to 30 robots. In the separate 25 Hz recording `N40_PWM20_D40`, the first 50 seconds calibrate the camera. Two seconds of history then leave 277.8 seconds on the simulation grid.

Each size has one launch. The eight sweep stages share robots. Seeds 42 through 49 give repeated simulations of the same initial conditions. We average each statistic over seeds before computing absolute errors by size. These runs cannot establish uncertainty across independent recordings.

## Results over the first 50 seconds

![Measured and simulated speed, proximity and displacement across nine swarm sizes](../results/simulation/closed/summary.svg)

For $N=6,8,10,12,16,20,24,30$, the median absolute error in the fraction of robots with a neighbour fell from **12.7 to 0.8 percentage points** when we added the fitted neighbour terms to the stochastic control. The corresponding error for the largest connected component fell from 4.5 to 1.6 points. Mean speed error fell from 0.250 to 0.106 cm/s. The deterministic local rule missed proximity by 29.1 points.

A pair forms an edge when the distance between its centres is less than $1.10D=5.357$ cm. *Nearby* averages the fraction of robots with at least one edge. *Largest* averages the size of the largest connected component divided by $N$. The ten-second mean squared displacement (MSD) averages $\|p_i(t+10)-p_i(t)\|^2$ over all eligible starts and robots. It measures how far a robot travels from its own starting point over that interval, independently in each trajectory.

### Separate recording with 40 robots

| Model | Speed, cm/s | Mean absolute spin, rad/s | Nearby | Largest | MSD at 10 s, cm² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recording | 2.62 | 3.79 | 86.7% | 45.0% | 4.95 |
| `base` | 1.09 | 3.32 | 97.5% | 85.9% | 0.54 |
| `local` | 1.25 | 3.33 | 84.3% | 35.7% | 0.68 |
| `noisy_base` | 1.98 | 3.48 | 96.0% | 83.3% | 13.78 |
| `noisy` | 2.16 | 3.48 | 92.7% | 67.4% | 13.48 |
| `body_block` | 2.28 | 3.34 | 93.6% | 72.1% | 19.68 |
| `arena_iid` | 2.14 | 3.48 | 92.5% | 67.2% | 13.82 |
| `arena_block` | 2.26 | 3.33 | 92.3% | 65.3% | 9.39 |
| `anchored` | 2.30 | 3.71 | 92.3% | 64.3% | 9.45 |

The deterministic local rule keeps robots close to their starting points. Independent residuals increase speed but let the robots travel too far. Preserving two seconds of residuals in arena coordinates reduces the ten-second MSD from 13.82 to 9.39 cm². Preserving them in rotating body coordinates increases it from 13.48 to 19.68 cm². Even the arena blocks overestimate displacement at every tested size.

The fitted neighbours reduce excessive clustering relative to the refitted control. Constraints still move 71.5% of the proposed robot positions in `noisy` and 18.5% in `local`. At this density the geometric correction makes a substantial contribution to the dynamics.

## What happens over 277.8 seconds?

At 40 robots the deterministic model slows down from 1.25 to 0.71 cm/s between the first and last 50 seconds. In the recording the speed changes from 2.62 to 2.61 cm/s. The model's mean absolute spin falls from 3.33 to 1.18 rad/s. With spin held constant the last-window speed is 1.34 cm/s.

For each robot we compare the sign of its mean spin in the last 50 seconds with the sign in the initial two seconds. Temporary reversals within a window do not count as a change of mean direction.

| Last 50 s | Mean absolute spin, rad/s | Opposite direction | Largest | MSD at 10 s, cm² |
| --- | ---: | ---: | ---: | ---: |
| Recording | 3.78 | 0% | 48.4% | 5.59 |
| Independent residuals | 3.31 | 36.9% | 68.7% | 14.56 |
| Arena blocks | 2.67 | 31.9% | 64.4% | 9.96 |
| Arena blocks with initial spin reference | 3.72 | 0% | 63.7% | 9.49 |

Holding the initial reference fixed preserves the mean direction in all eight runs. The same change leaves the largest component too large. A candidate model for spin can therefore pass a directional check while failing a collective one. A useful next test would compare relative motion along and across the line of centres during encounters, including the duration of each encounter.

## Position accuracy

For this single 40-robot launch, position RMSE for the deterministic local model is 0.54 cm after 0.20 s, 1.64 cm after 2 s and 4.42 cm after 50 s. Keeping every centre at its initial position gives 0.61, 1.46 and 4.54 cm. Both stay below one body diameter over 50 seconds. This threshold alone gives little evidence of trajectory prediction in a crowded arena.

[Position errors](../results/simulation/closed/positions.csv) keep robot IDs fixed. An empty `first_diameter_s` means the threshold was never reached in the first 50 seconds. The [collective statistics](../rtj/simulation/collective.py) use endpoints after launch for occupancy, ten equal-width radial bins for the distance from the centre and half the sum of absolute bin differences for radial total variation. Velocity and spin use differences of positions and unwrapped angles on the common time grid.

## Reproduce

From the repository root, install the standard requirements and fetch the verified sweeps. The saved coefficient files are sufficient for this run.

```bash
python -m pip install -r requirements.txt
python -m rtj.io.sweeps
python -m rtj.simulation.run_closed --workers 4 --out runs/closed
python -m rtj.reports.closed_view --input runs/closed/traces.npz --out runs/closed/view.html
```

Open `runs/closed/view.html` locally. Pick a size, a model and a robot to compare its path against the recording. The viewer stores the measured tracks, two deterministic runs and seed 42 for three stochastic runs. The video shows the first 50 seconds of the recording, the local rule and independent residuals at twice real time. Video interpolation affects display only.

The chart and video are optional. Video rendering needs DejaVu Sans and FFmpeg with libx264.

```bash
python -m pip install matplotlib "Pillow>=9.1"
python -m rtj.reports.closed_summary --input runs/closed/statistics.csv --out runs/closed/summary.svg
python -m rtj.reports.closed_video --input runs/closed/traces.npz --out runs/closed/RTJ_N40.mp4
```
