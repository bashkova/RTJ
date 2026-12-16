# Does a rule learned from two robots work with four?

We trained one equation per robot while it moved with a single neighbour. We then used the same coefficients after two more robots joined the arena. **None of the six robots showed lower error during contacts when we added neighbour terms.** Four had no contacts during validation. Only one pair supplied contacts in every block, so the data leave considerable uncertainty about the effect of an encounter.

[Equations and RMSE by ID](../results/local/small/scores.csv) · [Summary](../results/local/small/summary.json) · [Candidate terms, coefficients and errors by regime](../results/local/small/scores.json) · [Method notes in Russian](NOTES.ru.md)

## Recordings and splits

Each of the three [experimental series](../data/README.md) contains a two-robot stage and a four-robot stage. Each stage lasts 57 s at 50 Hz, with PWM 20 and a 40 cm arena. The pair retains its IDs when the swarm grows.

| Series | IDs at N = 2 | IDs at N = 4 | Pair contact runs at N = 2 | Pair contact frames at N = 2 |
| --- | --- | --- | ---: | ---: |
| 1 | 68, 77 | 45, 55, 68, 77 | 6 | 64 |
| 2 | 5, 29 | 5, 29, 34, 46 | 1 | 6 |
| 3 | 46, 76 | 8, 28, 46, 76 | 8 | 95 |

The table counts each pair once, using frames with two complete speed windows. One run lasts as long as the measured centre distance stays below $1.10D$, where $D=4.87$ cm is the robot diameter. The wall indicator turns on when the body comes within $0.25D$ of the wall. Both indicators use unsmoothed positions and approximate physical contact.

We fit one equation to a continuous trajectory across all motion regimes. At frame $k$, each speed estimate is the slope of unwrapped heading against time in a ten-frame window. The [local model](LOCAL_SPIN.md) uses windows centred 0.20 s apart. Its target in rad/s is

$$
\Delta\omega_i(k) = \widehat\omega_i[k+1,k+10] - \widehat\omega_i[k-9,k].
$$

Only measurements available through $k$ enter the predictors. The fitted equation describes a finite time interval. Estimating an instantaneous acceleration would require further assumptions.

| Protocol | Source | Test | Robot comparisons |
| --- | --- | --- | ---: |
| `time_N2` | First 80% of a two-robot stage | Last 20% of the same stage | 6 |
| `time_N4` | First 80% of a four-robot stage | Last 20% of the same stage | 12 |
| `N2_to_N4` | Entire two-robot stage | Four-robot stage of the same series | 6 |
| `repeat_N4` | ID 46 in series 2 at N = 4 | ID 46 in series 3 at N = 4 | 1 |

No ID recurs across series at $N=2$. At $N=4$, only ID 46 recurs. The 25 comparisons reuse recordings across protocols and cannot be treated as independent replicates.

The first 75% of each source supplies the fitting block and the remaining quarter supplies validation. In the two time splits, that leaves 1,710 raw frames for fitting, 570 for validation and 571 for testing. We exclude windows that cross a block boundary when comparing candidates. After choosing terms, we refit on the whole source and freeze the coefficients for testing.

## What each comparison measures

The four baseline models use separate term selection. The `self` model uses an intercept and the previous speed. The `pair` and `wall` models also allow neighbour and wall features respectively. The `full` model allows both. Comparing `full` with `wall` on frames with neighbours estimates the benefit of allowing neighbour features. Comparing `full` with `pair` near the wall gives the corresponding wall estimate. Both comparisons include simultaneous contacts. The full JSON also reports `free`, `pair_only`, `wall_only` and `both` separately.

[EPDE](../rtj/epde/local_spin.py) searches for terms to predict $\Delta\omega/0.20$ in `forward` mode. It can use the previous speed, geometric features that vary within the fitting block and products of two factors. We pool the first Pareto fronts from three seeds, include an intercept and fit each candidate to $\Delta\omega$ by ordinary least squares in the same units as the baseline. Both methods discard rank-deficient fits and choose the fewest coefficients among candidates within 0.1% of the lowest validation RMSE.

To test a selected equation, we remove all terms involving neighbours, including products, and refit the remaining coefficients on the same source. The result is `epde_no_pair`. Repeating this procedure for wall features gives `epde_no_wall`. This distinction matters because EPDE can beat `full` by dropping a poorly estimated interaction altogether.

## Results

The tables give the median percentage reduction in RMSE across eligible robot comparisons. Each comparison contributes $100(1-\mathrm{RMSE}_{\mathrm{model}}/\mathrm{RMSE}_{\mathrm{reference}})$. Positive values mean lower error. A contact comparison requires contact frames in both the fitting block and the test, with a nonzero reference error. Blank RMSE cells in the CSV indicate missing observations. In the summary, `with_validation_exposure` counts eligible cases where the regime also occurred during validation.

### All forecast frames

| Test | Robot comparisons | `full` vs `self` | EPDE vs `full` |
| --- | ---: | ---: | ---: |
| Last 20%, N = 2 | 6 | +0.14% | −0.05% |
| Last 20%, N = 4 | 12 | −0.05% | +0.03% |
| Transfer from 2 to 4 | 6 | 0.00% | 0.00% |
| New series, N = 4, ID 46 | 1 | +1.05% | +0.10% |

### Frames with at least one neighbour

| Test | Eligible comparisons | `full` vs `wall` | EPDE vs `full` | EPDE vs `epde_no_pair` |
| --- | ---: | ---: | ---: | ---: |
| Last 20%, N = 2 | 2 | +9.29% | −51.11% | −39.70% |
| Last 20%, N = 4 | 10 | −1.19% | +4.52% | 0.00% |
| Transfer from 2 to 4 | 6 | 0.00% | 0.00% | 0.00% |
| New series, N = 4, ID 46 | 1 | −3.70% | +3.23% | −0.35% |

**Two robots.** Both eligible comparisons come from the same 13-frame encounter between IDs 46 and 76. Changing the contact threshold from [1.05](../results/local/small/baseline_alpha105.json) to [1.15](../results/local/small/baseline_alpha115.json) increased the number of qualifying test frames from 3 to 27 and changed the median baseline gain from −18.36% to +20.55%. The threshold affects both training features and test membership.

**Four robots.** On contact frames EPDE beat `full` six times, tied twice and lost twice. Within the selected EPDE equations, neighbour terms helped IDs 45 and 46 and hurt IDs 68 and 5. The other six equations omitted neighbour terms. For ID 28, the fitting block contained just three contact frames. An intercept and previous speed alone reduced contact RMSE by 64% relative to `full`.

**Wall proximity.** Only the four-robot time split had wall observations in both fit and test for the same ID. Among four eligible comparisons, the median reduction in wall-frame RMSE was 2.66% for `full` versus `pair` and 0% for EPDE versus `epde_no_wall`.

**Transfer from two to four.** Adding neighbour features yielded five ties and one loss for the baseline. EPDE yielded four ties and two losses relative to its reduced equation. Only IDs 46 and 76 had contact frames in all three blocks. Both methods selected equations without neighbours for these two robots.

### The repeat recording for ID 46

At $N=4$ in series 2, the selected structure appeared on the first Pareto front for all three seeds. Refitting on the full source gave

$$
\widehat{\Delta\omega}_{46}=1.82255-0.51281\,\omega^-_{46}
+\left(1.10703-0.18733\,\omega^-_{46}\right) B_{46},
\qquad B_i=\sum_{j\ne i} C_{ij}\sin\beta_{ij}.
$$

Here $\beta_{ij}$ is the bearing to neighbour $j$ in robot $i$’s frame. Fitting the same terms with different coefficients on the first 80% of series 2 gave a 3.46% gain from $B_i$ on contact frames in the last 20%. In series 3, the error on 89 contact frames was 0.67354 rad/s with $B_i$ and 0.67119 rad/s without it. The gain disappeared in the new recording.

## Reproduce the experiment

From the repository root, download the archives and run the [baseline](../rtj/local/small.py). To use an existing archive directory, pass `--folder` to both `rtj.io.sweeps` and `rtj.local.small`.

```bash
python -m pip install -r requirements.txt
python -m rtj.io.sweeps
python -m rtj.local.small --out runs/small_baseline
python -m rtj.local.small --alpha 1.05 --out runs/small_105
python -m rtj.local.small --alpha 1.15 --out runs/small_115
```

The optional search requires Git to install the [pinned EPDE revision](https://github.com/ITMO-NSS-team/EPDE/tree/1e4e6a7744ed1882c4f0c1fe3ea3f7fbfb5951da). The reference run used these Bash settings.

```bash
python -m pip install -r requirements-epde.txt
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m rtj.local.small --epde --workers 4 --out runs/small_epde
```

We used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and PyTorch 2.8.0 on CPU. NSGA-II ran in `plain` mode with an initial population of 12, automatic expansion when needed, five epochs and seeds 42, 43 and 44.

In a pilot run, the `dyad` instability metric failed to initialise a population for some training trajectories. The reported searches use `chi2_centered` throughout and stop on initialisation failure. If an auxiliary least-squares problem is singular, EPDE can use a regular mutation in place of its `fill-and-prune` move. Runs with three and four workers produced identical `scores.json` files.

Each command that fits models writes `summary.json`, `scores.csv` and `scores.json`. The column `epde_seeds_for_selected_terms` lists the seeds whose candidate sets included the selected terms. Repeated selection tells us how consistently the search found a structure. Separate recordings test whether it predicts new observations.
