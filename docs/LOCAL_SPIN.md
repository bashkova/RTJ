# Predicting a robot’s change in angular speed

Does a robot’s position relative to its neighbours and the wall improve predictions of its spin in another recording? In the 40-robot experiments, adding neighbour features reduced the median error on contact frames by 0.44% at PWM 10 and 0.00% at PWM 20. The estimate depended on the distance threshold.

[Equations at PWM 10](../results/local/local_spin_N40_PWM10_D40_to_D41.csv) · [Equations at PWM 20](../results/local/local_spin_N40_PWM20_D40_to_D41.csv) · [Two and four robots](SMALL_SWARM.md) · [Method notes in Russian](NOTES.ru.md)

## One equation per robot

Each fit uses a continuous recording of one focal robot. Other tracks supply the relative positions and headings of nearby robots. Even a contact lasting a few frames contributes observations to the same fit. The time series retains all the intervening frames. With `--robot all`, each ID gets its own terms and coefficients.

Let $p_i$ denote the centre of robot $i$ in cm, $\theta_i$ its heading in radians and $\omega_i=\dot\theta_i$ its angular speed. The working hypothesis for continuous motion is

$$
\dot\omega_i = f_i(\omega_i)
+\sum_{j\ne i} C_{ij}g_i(r_{ij}/D,\beta_{ij},\delta_{ij})
+W_i h_i(q_i/D,\psi_i).
$$

The [estimator](../rtj/local/spin.py) measures a **finite change in angular speed**. At frame $k$, fit a straight line to unwrapped heading versus time in each of two disjoint windows. The slope $\omega_i^-$ uses frames $k-m+1$ through $k$. The slope $\omega_i^+$ uses frames $k+1$ through $k+m$. Their centres are $H=m\Delta t$ apart. Five frames at 25 Hz and ten frames at 50 Hz both give $H=0.20$ s.

$$
\underbrace{\omega_i^+ - \omega_i^-}_{\Delta\omega_i\ \text{in rad/s}} =
a_i + b_i\omega_i^- + \sum_{j\ne i} C_{ij}(k) G_i(k,j) + W_i(k) B_i(k) + \varepsilon_{ik}.
$$

The predictors use the measured history through $k$ and the geometry at $k$. Only the target uses later frames. To predict the next slope, add the predicted change to $\omega_i^-$. Both forecasts have the same error in rad/s. These coefficients apply at the chosen horizon. A one-step forecast alone cannot establish the instantaneous acceleration, the causal effect of a collision or a closed system for swarm simulation.

## Contact geometry

For robot diameter $D=4.87$ cm, arena centre $c$ and physical arena radius $R$, let $r_{ij}=\lVert p_j-p_i\rVert_2$ and $q_i=R-D/2-\lVert p_i-c\rVert_2$. The latter is the gap between the body and the wall. The unsmoothed positions give the indicators

$$
C_{ij}=\mathbf{1}_{i\ne j}\mathbf{1}_{r_{ij}<\alpha D},\qquad
W_i=\mathbf{1}_{q_i<\eta D},\qquad
\alpha=1.10,\quad \eta=0.25.
$$

At the default threshold, centres closer than 5.357 cm count as a contact. This geometric proxy can include near misses. In the focal robot’s frame, $\beta_{ij}=\arg(p_j-p_i)-\theta_i$ is the bearing to the neighbour, $\delta_{ij}=\theta_j-\theta_i$ is the heading difference and $\psi_i=\arg(p_i-c)-\theta_i$ points towards the wall.

| Terms in the output | Value at frame $k$ |
| --- | --- |
| `const`, `omega` | 1 and the preceding slope $\omega_i^-$ |
| `n` | Number of neighbours within the threshold |
| `proximity` | Sum of $\max(0,\alpha-r_{ij}/D)$ over $j\ne i$ |
| `bearing_cos`, `bearing_sin` | Sums of the cosine and sine of $\beta_{ij}$ over contacts |
| `align_cos`, `align_sin` | Sums of the cosine and sine of $\delta_{ij}$ over contacts |
| `wall` | $W_i$ |
| `wall_depth` | $\max(0,\eta-q_i/D)$ |
| `wall_cos`, `wall_sin` | $W_i\cos\psi_i$ and $W_i\sin\psi_i$ |

The baseline assumes that each neighbour contributes through the same function and that these contributions add. Two neighbours on opposite sides can cancel in the bearing sums while `n` still equals two. Wall and neighbour features can be active together.

## Selection and testing

1. Split the source recording at 75% of its raw frames. Fit candidates on the first block and select terms on the last quarter. Exclude every forecast whose two windows cross the split.
2. Start with an intercept and the previous slope. If the slope is constant, keep only the intercept as the starting model. Try up to three additional groups from the table, keeping each sine and cosine together. Fit by ordinary least squares and discard rank-deficient designs.
3. Select each model separately. Among candidates within 0.1% of the lowest validation RMSE, choose the one with the fewest coefficients. Refit those terms on the entire source recording. Freeze the coefficients before scoring the same robot in the second recording.
4. Compare predictions at identical frames, using the observed history up to each forecast. The JSON report separates `free`, `pair_only`, `wall_only` and `both`. A missing regime has RMSE `null`.

The `full` model can use either or both types of interaction. Selection may omit them entirely.

| Comparison | Question | Test frames |
| --- | --- | --- |
| `full` vs `self` | Do local features help beyond the robot’s own spin? | All frames with two complete windows |
| `full` vs `wall` | Do neighbours help when wall features are available? | Any neighbour, including simultaneous wall contact |
| `full` vs `pair` | Does the wall help when neighbour features are available? | Near the wall, including simultaneous neighbour contact |

For each ID the gain is $100(1-\mathrm{RMSE}_{\mathrm{full}}/\mathrm{RMSE}_{\mathrm{reference}})$. Positive values mean lower error. Each interaction comparison requires the relevant regime in the fitting block and in the test recording. We omit near-zero reference errors from percentage comparisons and give each eligible ID equal weight in the median.

## Results for 40 robots

The source arena was 40 cm across and the test arena 41 cm. At PWM 10 the two recordings shared 39 IDs. At PWM 20 they shared all 40. After calibration and windowing, each ID had 6,991 test forecasts. Adjacent forecasts overlap and robots share the same arena, so the 79 comparisons across four recordings are dependent.

| PWM | Features added | Improved | Tied | Worse | Median RMSE reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| 10 | Neighbours and wall | 22 | 4 | 13 | 0.18% |
| 10 | Neighbours given wall | 23 | 5 | 11 | 0.44% |
| 10 | Wall given neighbours | 4 | 9 | 6 | 0.00% |
| 20 | Neighbours and wall | 13 | 8 | 19 | 0.00% |
| 20 | Neighbours given wall | 17 | 13 | 10 | 0.00% |
| 20 | Wall given neighbours | 5 | 8 | 5 | 0.00% |

For example, the model for ID 45 at PWM 20 selected the neighbour count and wall features. On the second recording, the overall RMSE rose from 1.085 rad/s for `self` to 1.109 rad/s for `full`.

### Contact duration and threshold sensitivity

A run for the directed pair $(i,j)$ ends when neighbour $j$ leaves the contact zone, even if another neighbour remains. Both directions can count. Runs are clipped at test boundaries. The JSON field `pair_run_histogram` records run lengths in frames. The field `episodes` counts continuous intervals within a regime, so the identity of the neighbour may change.

| PWM | Median pair run | Runs of at most 15 frames | Frames with neighbours | Free motion | Wall frames with neighbours |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 | 10 frames | 64.8% | 89.6% | 4.1% | 82.4% |
| 20 | 5 frames | 88.9% | 83.5% | 7.3% | 73.6% |

Changing `--alpha` changes both the predictors and the frames scored as contacts. For thresholds of 1.05, 1.10 and 1.15, the median gains from neighbour features were 0.63%, 0.44% and 0.00% at PWM 10. All three medians were zero at PWM 20.

## Reproduce the comparison

Run from the repository root with Python 3.10+ and NumPy. We used Python 3.12 and NumPy 2.3.5. The [swarm loader](../rtj/io/swarm.py) reads pickle files, so use recordings from a trusted source.

```bash
python -m unittest -v tests.test_local_spin
python -m rtj.local.run_spin --train N40_PWM20_D40 --test N40_PWM20_D41 --robot 45 --out runs/id45.json
for pwm in 10 20; do
  python -m rtj.local.run_spin --train N40_PWM${pwm}_D40 --test N40_PWM${pwm}_D41 \
    --robot all --out runs/spin_${pwm}.json \
    --table runs/local_spin_N40_PWM${pwm}_D40_to_D41.csv
done
```

For each built-in video, `arena_envelope` estimates the centre and outer radius of the robot centre tracks in pixels from the first 50 seconds of positions. Dividing this radius by $R-D/2$ gives pixels per cm. The [runner](../rtj/local/run_spin.py) excludes those 50 seconds from test scoring. Use an external calibration if the robots rarely reach the wall.

### Notebook input

Save each recording as a separate NPZ. Positions, arena centre and physical radius must all use centimetres. A 40 cm arena has radius 20 cm. Check the coordinate scale before exporting.

```python
import numpy as np

def export_recording(raw_data, path, center_cm, radius_cm):
    np.savez(path, time=raw_data.time, positions=raw_data.positions,
             angles=raw_data.angles, robot_ids=raw_data.robot_ids,
             center=center_cm, radius=radius_cm,
             recording_id=str(raw_data.recording_id))
```

Use a uniform time grid without gaps. Supply `time` in seconds with shape `(T,)`, `positions` with shape `(T, N, 2)`, `angles` in radians with shape `(T, N)` and integer `robot_ids` with shape `(N,)`. Heading and position angles must use the same convention. Unwrapping assumes less than $\pi$ radians of rotation per frame. Use distinct recording IDs and match the same physical robot across recordings.

For example, with 50 Hz recordings, use ten frames per slope to keep the horizon at 0.20 s.

```bash
python -m rtj.local.run_spin --train exp1.npz --test exp2.npz --robot 55 --window 10 --out runs/id55.json
```
