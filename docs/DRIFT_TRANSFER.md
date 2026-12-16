# A shared rule for translational velocity

Can one set of coefficients predict how robots move when the swarm size changes? We fitted a seven-term vector equation to all 16 robots in the first sweep, then froze the coefficients. Adding the two neighbour terms reduced the velocity error in every test stage. The clearest gain came when a neighbour was close and the focal robot was away from the wall.

This experiment predicts the **next 0.20 s of translation**. The [angular model](LOCAL_SPIN.md) addresses a different question about changes in spin.

[Per-stage errors](../results/local/drift_transfer/scores.csv) · [Method notes in Russian](NOTES.ru.md)

## Held-out predictions

The test set contains stages with 6, 8, 10, 12, 16, 20, 24 and 30 robots in each of sweeps 2 and 3. The first two columns give the median percentage reduction in vector RMSE across these 16 stages. The last two columns give the result for a separate 40-robot recording. All four columns compare a local model with a control fitted on the same source after removing both neighbour terms.

| Forecast origins | Sweeps | Sweeps, one-frame gap | N = 40 | N = 40, one-frame gap |
| --- | ---: | ---: | ---: | ---: |
| All | 3.46% | 3.25% | 9.74% | 7.90% |
| At least one neighbour | 11.06% | 10.09% | 11.16% | 9.16% |
| Neighbour, away from wall | 11.59% | 10.62% | 12.32% | 10.09% |
| Neighbour and wall | 9.26% | 8.80% | 8.76% | 7.18% |
| No neighbour | 0.08% | 0.13% | −0.45% | −0.84% |

At 40 robots, RMSE over all origins fell from 3.191 to 2.880 cm/s. On origins with neighbours it fell from 3.217 to 2.858 cm/s. Even with both neighbour terms zero, the predictions can differ slightly because the control estimates its own coefficients.

The two sweeps share robots across stages, and consecutive forecasts overlap. The 16 stages describe two experimental series. They do not establish 16 independent replications. The 40-robot recording has a different frame rate and camera calibration. Its result tests transfer across recording conditions as well as size. We did not match IDs across cohorts.

## The fitted rule

For robot $i$, let $p_i$ denote position in cm, $e_i$ the heading unit vector, and $J$ a counterclockwise quarter-turn in the coordinate plane. Set $H=0.20$ s. The input velocity is $v_i^-=(p_i(t)-p_i(t-H))/H$. The turn angle $\delta_i=\theta_i(t)-\theta_i(t-H)$ uses the same past interval.

$$
\begin{aligned}
\widehat v_i^+ ={}& 0.6292 v_i^- + 0.3161 e_i + 1.2388\sin(\delta_i)J e_i \\
 &+ (0.4135 + 0.3473 c_{iw})w_i \\
 &+ \sum_{j\ne i} C_{ij}(0.4719+0.3485 c_{ij})u_{ij}.
\end{aligned}
$$

- $u_{ij}=(p_i-p_j)/\|p_i-p_j\|$ points from the neighbour toward the focal robot. The indicator $C_{ij}$ is one when the centres are less than $1.10D$ apart, with $D=4.87$ cm.
- $c_{ij}=\max(0,-(v_i^- - v_j^-)\cdot u_{ij})$ is the speed at which the robots approach each other along that line. Faster approach increases the predicted outward component.
- $w_i$ points toward the arena centre and has unit length when the gap between the body and wall is less than $0.25D$. Elsewhere it is zero. The approach speed toward the wall is $c_{iw}=\max(0,-v_i^-\cdot w_i)$.

Each vector has a single scalar coefficient shared by the two camera axes. The [fit](../rtj/local/drift_transfer.py) uses ordinary least squares over 43,696 robot–time origins, with equal weight per origin. The same coefficients apply to every ID and swarm size. The measured improvement supports a short-horizon prediction rule. It does not identify a force law or test the stability of a free-running simulation.

## Timing and checks

We discard the first 2 s of each 50 Hz stage before building the windows. The [sweep calibration](../data/README.md) uses published geometry estimates from stages with 20–30 robots. For the 25 Hz recording `N40_PWM20_D40`, the first 50 s determine the camera scale and centre and are excluded from scoring. The common horizon spans 10 frames at 50 Hz and 5 frames at 25 Hz.

The main target $(p_i(t+H)-p_i(t))/H$ shares one position with the predictors. Tracking error at that frame could affect both. In the gap control we move the entire target interval forward by one camera frame, 20 ms or 40 ms respectively. We fit both models again on the original 16-robot stage with this target, then freeze them. This removes the shared frame and leaves one fewer forecast origin per robot. The near-neighbour gains persist.

For each recording and regime, RMSE is the square root of the mean squared Euclidean velocity error. The gain equals $100(1-\mathrm{RMSE}_{\rm local}/\mathrm{RMSE}_{\rm base})$. Regimes are assigned at the forecast origin for both targets.

## Reproduce

Run from the repository root with NumPy installed.

```bash
python -m rtj.io.sweeps
python -m rtj.local.drift_transfer --out runs/drift_transfer
python -m unittest tests.test_drift_transfer
```

[Coefficients and calibration](../results/local/drift_transfer/models.json) · [Per-stage errors](../results/local/drift_transfer/scores.csv) · [Gap control](../results/local/drift_transfer/scores_gap.csv)
