"""Observables on a common time grid for recorded and simulated swarms."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def _contacts(points, threshold):
    """Average contact occupancy, degree and largest component over frames."""
    frames, n = points.shape[:2]
    i, j = np.triu_indices(n, k=1)
    occupied = edges = largest = 0
    for start in range(0, frames, 256):
        block = points[start:start + 256]
        delta = block[:, i] - block[:, j]
        time, pair = np.nonzero(np.sum(delta ** 2, axis=-1) < threshold ** 2)
        edges += len(pair)

        # A separate block of n vertices per frame keeps successive graphs disjoint.
        size = len(block) * n
        src, dst = time * n + i[pair], time * n + j[pair]
        incident = np.zeros(size, dtype=bool)
        incident[src] = incident[dst] = True
        occupied += np.count_nonzero(incident)
        graph = csr_matrix((np.ones(len(src), dtype=bool), (src, dst)), shape=(size, size))
        _, labels = connected_components(graph, directed=False)
        component_sizes = np.bincount(labels)[labels].reshape(len(block), n)
        largest += component_sizes.max(axis=1).sum()

    count = frames * n
    return float(occupied / count), float(2 * edges / count), float(largest / count)


def statistics(pos, angle, step=0.2, diameter=4.87, radius=20.):
    """Summarise centred positions (T,N,2) in cm and unwrapped angles (T,N) in rad.

    Frame zero supplies the displacement origin. Occupancy and contact metrics
    use only frames 1 through T-1. Circulation is signed tangential speed at the
    start of each displacement, with zero contribution at the arena centre.
    """
    pos, angle = np.asarray(pos, dtype=float), np.asarray(angle, dtype=float)
    if (pos.ndim != 3 or pos.shape[2] != 2 or len(pos) < 2 or pos.shape[1] < 1
            or angle.shape != pos.shape[:2]):
        raise ValueError("Expected (T,N,2) positions and (T,N) angles for T >= 2 and N >= 1")
    if not (np.isfinite(pos).all() and np.isfinite(angle).all()):
        raise ValueError("Positions and angles must be finite")
    if (not np.isfinite([step, diameter, radius]).all() or step <= 0
            or diameter <= 0 or radius <= diameter / 2):
        raise ValueError("Check time step, body diameter and physical arena radius")

    envelope = radius - diameter / 2
    distance = np.linalg.norm(pos, axis=2)
    r = distance[1:]
    hist = np.histogram(np.minimum(r / envelope, 1.), bins=10, range=(0., 1.))[0]
    fraction, degree, largest = _contacts(pos[1:], 1.10 * diameter)

    v = np.diff(pos, axis=0) / step
    cross = pos[:-1, :, 0] * v[..., 1] - pos[:-1, :, 1] * v[..., 0]
    tangential = np.divide(cross, distance[:-1], out=np.zeros_like(cross), where=distance[:-1] > 0)

    # Never substitute a different lag or extrapolate a short trajectory.
    lag = round(10. / step)
    msd = None
    if 0 < lag < len(pos) and np.isclose(lag * step, 10., rtol=1e-9, atol=1e-9):
        msd = float(np.mean(np.sum((pos[lag:] - pos[:-lag]) ** 2, axis=-1)))

    return dict(speed_cm_s=float(np.mean(np.linalg.norm(v, axis=2))),
                abs_spin_rad_s=float(np.mean(np.abs(np.diff(angle, axis=0))) / step),
                contact_fraction=fraction, mean_degree=degree,
                largest_component_fraction=largest,
                wall_fraction=float(np.mean(envelope - r < 0.25 * diameter)),
                radius_cm=float(np.mean(r)), radial_hist=(hist / r.size).tolist(),
                circulation_cm_s=float(np.mean(tangential)), msd_10s_cm2=msd)


def radial_tv(a, b):
    """Total variation distance between two normalised radial histograms."""
    return float(0.5 * np.abs(np.subtract(a["radial_hist"], b["radial_hist"])).sum())
