# Does a neighbour help predict spin as the swarm grows?

At 30 robots, the same 30 IDs appear in three experiments. This gives each fitted equation two tests on new recordings. A neighbour term helped 6 robots on the first test and 4 on the second. **No robot benefited on both tests** when we measured its EPDE equation on all contact frames. The baseline search gave two repeat gains, for IDs 28 and 75.

[Individual equations](../results/local/spin_transfer/laws.json) · [Errors by ID](../results/local/spin_transfer/scores.csv) · [Summary](../results/local/spin_transfer/summary.csv) · [Method notes in Russian](NOTES.ru.md)

## One equation per robot

We use the [angular response](LOCAL_SPIN.md) and [EPDE settings](SMALL_SWARM.md) from the small-swarm study. After dropping the first two seconds of each stage to avoid early tracking jumps, we estimate angular speeds from two consecutive ten-frame windows. Their centres are 0.20 s apart. The response is the difference of those estimates in rad/s. A contact frame requires at least one other centre within $1.10D$, where $D=4.87$ cm.

The [runner](../rtj/local/spin_transfer.py) fits each ID separately in sweep 2. The first 75% of each source stage supplies candidates and the last 25% selects the structure. We exclude windows that cross this split. We then refit the selected coefficients on that source stage and keep them fixed for all tests. Across eight sizes this gives 126 individual fits and 378 EPDE searches with three seeds per fit.

| Protocol | Test recording | Matched comparisons |
| --- | --- | ---: |
| `repeat` | Same size in sweep 3 | 92 |
| `growth` | 30 robots in sweep 3, after training at 6–24 | 96 |
| `replication` | 30 robots in sweep 1, after training at 30 | 30 |

Robot IDs and recordings recur across these comparisons, so the 218 scores are dependent. All sweeps use PWM 20 and a 40 cm arena. The [published geometry](../data/README.md) uses positions from stages with 20–30 robots. The tests therefore assess frozen dynamics under a fixed calibration procedure.

## What changes when we remove neighbours?

In the baseline search we compare the full library with a separately selected model restricted to self and wall features. For EPDE we remove neighbour terms, including products, from the chosen equation and refit the remaining coefficients on the same training data. A tie often means the selected model already omitted those terms. The two comparisons answer slightly different questions.

Each entry below is the median percentage reduction in RMSE across matched robots on frames with at least one neighbour. Positive values favour the model with neighbours. All matched IDs in these tests have contact frames in training, validation and testing.

| Robots | Matched IDs | Baseline | EPDE | EPDE wins | Ties | Losses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 3 | −6.06% | 0.00% | 0 | 2 | 1 |
| 8 | 5 | 0.00% | 0.00% | 1 | 2 | 2 |
| 10 | 5 | −1.22% | −0.03% | 0 | 2 | 3 |
| 12 | 5 | +0.82% | −0.43% | 1 | 0 | 4 |
| 16 | 10 | −0.25% | 0.00% | 3 | 5 | 2 |
| 20 | 14 | −0.23% | 0.00% | 2 | 6 | 6 |
| 24 | 20 | −0.14% | 0.00% | 2 | 9 | 9 |
| 30 | 30 | −0.47% | 0.00% | 6 | 13 | 11 |
| 30, second test | 30 | −0.28% | 0.00% | 4 | 13 | 13 |

In the growth tests, no starting size gave a positive median gain for the EPDE neighbour terms. For example, going from 16 to 30 robots gave 2 improvements, 7 ties and 7 losses.

At 30 robots, the result also depends on which frames we evaluate. Away from the wall, ID 39 improved by 0.92% and 1.00% on the two tests. Including simultaneous wall contacts changed those gains to −0.01% and +1.11%. This is an exploratory observation from 30 IDs.

## One equation for all robots

The [shared model](../rtj/local/shared_spin.py) pools rows across IDs after computing each trajectory’s history separately. It fits on sweep 1 at 16 robots and selects terms on sweep 2 at 16. The baseline uses the most recent speed $\omega_i^-$, the mean spin $m_i$ over the last two seconds, their interactions with the wall indicator $W_i$, and the direction $\psi_i$ to the nearest wall.

$$
\widehat{\Delta\omega_i} =
-0.88180\,\omega_i^- + 0.87636\,m_i
+ W_i(-0.02055\,\omega_i^- + 0.02177\,m_i - 0.03346\sin\psi_i).
$$

We tried one or two of five additional predictors at a common delay of 0, 40, 80 or 200 ms. They were the contact count times own speed, summed neighbour spin, proximity times own speed, and the sums of the sines of relative bearing and heading. The delay applies to the whole neighbour term. All candidates use the same forecast origins.

Of the [61 candidates](../results/local/shared_spin/models.json), the best one with a neighbour term added the sine of relative heading summed over contacts 200 ms earlier. Validation RMSE changed from 0.939760 to 0.939756 rad/s. The simpler equation above was within 0.1% of the minimum, so it won the selection.

The [test table](../results/local/shared_spin/scores.csv) also reports the best model required to include a neighbour term as `forced_pair`. Its change in all-frame RMSE was under 0.003% in either direction at every size in sweep 3 and on the separate 40-robot recording. This last recording has a different frame rate and inconsistent spin directions for some overlapping ID numbers. Only the shared model is applied across those datasets.

## Reproduce

From the repository root, install the pinned EPDE version and download the [verified archives](../data/README.md). The reference runs used Python 3.12, NumPy 2.3.5 and EPDE seeds 42, 43 and 44.

```bash
python -m pip install -r requirements-epde.txt
python -m rtj.io.sweeps
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m rtj.local.spin_transfer --epde --workers 4 --out runs/individual
python -m rtj.local.shared_spin --out runs/shared
```

Omit `--epde` to run only the individual baselines. Use `--sizes 30` to reproduce the two tests with all 30 IDs. The shared search uses NumPy and its own fixed candidate library.
