"""Swarm sizes 1 through 30 from the three 50 Hz EPDE experiments (PWM 20, D40)."""
import argparse
import hashlib
from pathlib import Path
import pickle
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from rtj.io.recording import Recording
from rtj.paths import ROOT

REVISION = "1e4e6a7744ed1882c4f0c1fe3ea3f7fbfb5951da"
SOURCE = f"https://raw.githubusercontent.com/ITMO-NSS-team/EPDE/{REVISION}/projects/robot"
ARCHIVES = ROOT / "data" / "sweeps"
DIGESTS = {
    1: "e879c09958e81767aab21c44bb45da545c93d0f27ec1e8be17577ef1b6c78eba",
    2: "8143b4426e5515ec5debaac8c43b3f3805554300abfbcd0c1d15c7033d7ddcc6",
    3: "0dd168d128f6232d3d1b04e6edb68dee7adf3a628f59250f5c8086d17a9f2926",
}
# Centre and mm per archive unit from results/pair_interactions_sweeps/physical/scale.csv.
# The published geometry uses positions from stages with 20 to 30 robots.
CALIBRATION = {
    1: (-0.17151411722706097, -0.47064343065778674, 9.605994119030349),
    2: (-0.23889362538622266, -0.5170341561086117, 9.448326628485535),
    3: (-0.17615330901079107, -0.2620350105270455, 9.407601496057465),
}


def verify(data, experiment):
    if hashlib.sha256(data).hexdigest() != DIGESTS[experiment]:
        raise ValueError(f"Unexpected checksum for Experiment_{experiment}.zip")


def download(folder=ARCHIVES):
    """Fetch only the pinned archives, leaving any existing files intact."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for experiment in DIGESTS:
        path = folder / f"Experiment_{experiment}.zip"
        if path.exists():
            verify(path.read_bytes(), experiment)
            continue
        with urlopen(f"{SOURCE}/{path.name}", timeout=90) as response:
            data = response.read(16 * 1024**2)
        verify(data, experiment)
        with path.open("xb") as file:
            file.write(data)


def load_stage(experiment, n, folder=ARCHIVES):
    """Read one complete recording. A verified ZIP fixes the exact pickle contents."""
    from io import BytesIO

    if n not in range(1, 31) or experiment not in DIGESTS:
        raise ValueError("Expected experiment 1, 2 or 3 and 1 <= N <= 30")
    data = (Path(folder) / f"Experiment_{experiment}.zip").read_bytes()
    verify(data, experiment)
    suffix = f"N={n}_[N=[1,30]_PWM_20_ccw_cw_D_40cm_exp_{experiment}].MP4.pickle"
    with ZipFile(BytesIO(data)) as archive:
        def read(channel):
            return pickle.loads(archive.read(f"Experiment_{experiment}/{channel}_{suffix}"))
        time, frames = np.asarray(read("time")), read("data")
    ids = np.array(sorted(int(entry[0]) for entry in frames[0]))
    if len(ids) != n or len(time) != len(frames) or not np.allclose(np.diff(time), 0.02):
        raise ValueError(f"Unexpected timing or number of robots in {suffix}")
    pos = np.full((len(time), n, 2), np.nan)
    angle = np.full((len(time), n), np.nan)
    column = {rid: j for j, rid in enumerate(ids)}
    for t, frame in enumerate(frames):
        for rid, degrees, point in frame:
            j = column[int(rid)]
            if np.isfinite(angle[t, j]):
                raise ValueError(f"Duplicate ID {rid} at frame {t}")
            pos[t, j] = point
            angle[t, j] = degrees
    cx, cy, mm = CALIBRATION[experiment]
    return Recording(time, (pos - [cx, cy]) * (mm / 10), np.unwrap(np.deg2rad(angle), axis=0),
                     ids, (0., 0.), 20., f"exp{experiment}_N{n}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVES)
    args = parser.parse_args()
    download(args.folder)
    print(f"Verified three archives in {args.folder}")
