# Robot trajectories

The repository includes single-robot CSVs at PWM 10 and PWM 20, and five recordings of larger swarms. Three additional experiments follow the same robots as the group grows. Run the examples from the repository root.

| Source | Robots | Sampling rate | Positions returned by the reader |
| --- | ---: | ---: | --- |
| [Single robot, PWM 20](single/pwm20.csv) | 1 | 50 Hz | centimetres from the arena centre |
| [Single robot, PWM 10](single/) | 1 | 25 Hz | pixels |
| [Swarm recordings](swarm/) | 30 or 40 | 25 Hz | pixels |
| [Downloaded experiments](#growing-swarms) | 1–30 per stage | 50 Hz | centimetres from the arena centre |

All readers return time in seconds and unwrapped angles in radians. A 0.20 s interval spans 5 sampling periods at 25 Hz and 10 at 50 Hz. Match the time interval when comparing models.

## Single robot

[The PWM 20 table](single/pwm20.csv) contains the three N = 1 stages from the pinned growth series. There are 3,000 rows per series, with time in seconds, positions in centimetres, unwrapped heading in radians, ID and a validity flag. The [preparation step](../rtj/rule/tracks.py) regenerates this table as `single_pwm20.csv` in the run folder and retains the full precision for fitting. The 25 Hz track below is preserved separately.

[The CSV reader](../rtj/io/single.py) aligns the time, x, y and heading channels recorded at PWM 10. It drops the first seven stationary frames, sets the first retained timestamp to zero and returns 1,494 samples.

```python
from rtj.io.single import load_track

time, x, y, angle = load_track()
```

## Swarm recordings

Each file contains 8,250 frames. A raw frame lists one `[id, heading_deg, (x_px, y_px)]` entry per robot. The files use Python pickle, so load only files from a trusted source.

| Recording tag | Robots | PWM | Arena diameter (cm) |
| --- | ---: | ---: | ---: |
| `N30_PWM10_D41` | 30 | 10 | 41 |
| `N40_PWM10_D40` | 40 | 10 | 40 |
| `N40_PWM10_D41` | 40 | 10 | 41 |
| `N40_PWM20_D40` | 40 | 20 | 40 |
| `N40_PWM20_D41` | 40 | 20 | 41 |

```python
from rtj.io.swarm import load_swarm, swarm_files, swarm_meta

files = {swarm_meta(path)["tag"]: path for path in swarm_files()}
time, x, y, angle, ids = load_swarm(files["N40_PWM20_D40"])
```

The arrays `x`, `y` and `angle` have shape `(frames, robots)`. Column `j` tracks robot `ids[j]`. Match IDs across recordings before comparing individual trajectories.

## Growing swarms

Download the three [experiment archives](https://github.com/ITMO-NSS-team/EPDE/tree/1e4e6a7744ed1882c4f0c1fe3ea3f7fbfb5951da/projects/robot) to `data/sweeps/` (about 41 MB in total).

```bash
python -m rtj.io.sweeps
```

If you already have `Experiment_1.zip`, `Experiment_2.zip` and `Experiment_3.zip`, pass their directory with `--folder` and use the same path for the `folder` argument of `load_stage`. The [reader](../rtj/io/sweeps.py) verifies the SHA-256 digest of each archive before reading its pickle files in memory.

Each experiment used PWM 20 and a 40 cm arena. The reader accepts stages from 1 to 30 robots. Most stages have 2,851 frames. Experiment 2 at 20 robots and experiment 3 at 30 robots have 2,850 each. Use `len(stage.time)` when splitting a recording.

```python
from rtj.io.sweeps import load_stage

pair = load_stage(experiment=2, n=2)
four = load_stage(experiment=2, n=4)
print(pair.robot_ids)  # [ 5 29]
print(four.robot_ids)  # [ 5 29 34 46]
```

Each stage has `positions` of shape `(frames, robots, 2)` and `angles` of shape `(frames, robots)`. The reader uses the [arena centre and scale](https://github.com/ITMO-NSS-team/EPDE/blob/1e4e6a7744ed1882c4f0c1fe3ea3f7fbfb5951da/projects/robot/results/pair_interactions_sweeps/physical/scale.csv) estimated from the stages with 20–30 robots in the same experiment. Those stages therefore contribute to the geometric calibration. The [small-swarm experiment](../docs/SMALL_SWARM.md) describes how to test the same robot across stages and across experiments.

## Geometry and contact thresholds

The suffixes `D40` and `D41` denote the arena diameter in centimetres. The robot diameter is 4.87 cm. The original analyses use different conversions from pixels to physical distances.

| Analysis | Conversion |
| --- | --- |
| [Local spin model](../rtj/local/run_spin.py) | Estimates the arena centre and scale from the first 50 s of each 25 Hz swarm recording. Test scoring starts after this calibration interval. |
| [Contact features in pixels](../rtj/io/swarm.py) | Uses `ROBOT_DIAMETER_PX = 230`, the first peak in the distribution of pairwise distances. |
| [Swarm simulation](../rtj/simulation/swarm.py) | Uses a [shared scale](../results/simulation/arena_scale.json) of 45.08 px/cm for the physical cap, giving a diameter of 219.55 px. |

For a new recording, supply positions, arena centre and physical arena radius in centimetres. A robot touching the wall has its centre one robot radius inside the arena. See the [NPZ export example](../docs/LOCAL_SPIN.md#notebook-input) for the full input format.
