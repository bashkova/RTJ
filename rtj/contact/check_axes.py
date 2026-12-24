"""Audit track axes against independently matched video intervals.

Usage: python -m rtj.contact.check_axes INPUT.csv [--out REPORT.csv]

One row describes one ID in one source at two matched frames. Image x goes
right and image y goes down. Track x and y are raw coordinates in cm. Supply
signed angular changes in degrees: manual video rotation with positive CCW,
and the uncorrected change of tracked heading. Both must refer to the same
short interval without an unobserved revolution. Only signs are tested.

The reported multipliers convert raw track deltas to right/up/CCW. They do
not establish tracking accuracy, certify missing sources, or approve a stage.
"""

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import sys


FIELDS = ('source', 'id', 'frame0', 'frame1', 'x0_px', 'y0_px', 'x1_px', 'y1_px',
          'video_ccw_deg', 'x0', 'y0', 'x1', 'y1', 'track_deg')
MIN_INTERVALS = 3
MIN_PIXELS = 5.
MIN_CM = .1
ANGLE_RANGE = (10., 150.)


def _wrap(deg):
    """Signed shortest change in [-180,180)."""
    x = deg % 360.
    return x if x < 180. else x - 360.


def _directions(row):
    """Yield the correction vote (+1 or -1) on each adequately measured axis."""
    values = {key: float(row[key]) for key in FIELDS[4:]}
    if not all(map(math.isfinite, values.values())):
        raise ValueError('nonfinite coordinate or angle')
    for axis, image_sign in (('x', 1), ('y', -1)):
        video = image_sign * (values[axis + '1_px'] - values[axis + '0_px'])
        track = values[axis + '1'] - values[axis + '0']
        if not math.isfinite(video) or not math.isfinite(track):
            raise ValueError('nonfinite displacement')
        if abs(video) >= MIN_PIXELS and abs(track) >= MIN_CM:
            yield axis, 1 if (video > 0) == (track > 0) else -1
    video = _wrap(values['video_ccw_deg'])
    track = _wrap(values['track_deg'])
    lo, hi = ANGLE_RANGE
    if lo <= abs(video) <= hi and lo <= abs(track) <= hi:
        yield 'theta', 1 if (video > 0) == (track > 0) else -1


def _independent(votes):
    """Maximum number of disjoint closed intervals, separately within each ID."""
    last = {}
    count = 0
    for end, start, robot, sign in sorted(votes):
        if start > last.get(robot, -1):
            count += 1
            last[robot] = end
    return count


def _report(source, rows):
    channels = defaultdict(list)
    for (robot, start, end), votes in rows.items():
        for axis, sign in votes:
            channels[axis].append((end, start, robot, sign))
    report = dict(source=source, status='unknown', reason='', y_sign='', theta_sign='',
                  n_intervals=len(rows))
    reasons = []
    signs = {}
    for axis in ('x', 'y', 'theta'):
        votes = channels[axis]
        n = _independent(votes)
        positive = sum(v[-1] > 0 for v in votes)
        negative = len(votes) - positive
        # The independent count governs support. Even an overlapping interval
        # can reveal disagreement and is included in the raw vote counts.
        report['n_' + axis] = n
        report[axis + '_plus'] = positive
        report[axis + '_minus'] = negative
        if n < MIN_INTERVALS:
            reasons.append('insufficient_' + axis)
        if positive and negative:
            reasons.append('conflict_' + axis)
        elif negative and axis == 'x':
            reasons.append('mirrored_x')
        signs[axis] = -1 if negative else 1
    if reasons:
        report['reason'] = '|'.join(reasons)
    else:
        report.update(status='resolved', y_sign=signs['y'], theta_sign=signs['theta'])
    return report


def audit(rows):
    """Validate an iterable of CSV dictionaries and return one report per source."""
    groups = defaultdict(dict)
    for line, row in enumerate(rows, start=2):
        try:
            if None in row or not all(k in row and row[k] is not None for k in FIELDS):
                raise ValueError('missing or extra CSV values')
            source = str(row['source']).strip()
            robot = str(row['id']).strip()
            if not source or not robot:
                raise ValueError('source and id are required')
            if robot.isdecimal():
                robot = str(int(robot))
            start, end = (int(str(row[k])) for k in ('frame0', 'frame1'))
            if not 0 <= start < end:
                raise ValueError('expected 0 <= frame0 < frame1')
            interval = (robot, start, end)
            if interval in groups[source]:
                raise ValueError('duplicate (source, id, frame0, frame1)')
            groups[source][interval] = tuple(_directions(row))
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f'Row {line} — {error}') from error
    if not groups:
        raise ValueError('No matched intervals')
    return [_report(source, groups[source]) for source in sorted(groups)]


def check_csv(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file, strict=True)
        header = reader.fieldnames or ()
        if len(set(header)) != len(header) or not set(FIELDS).issubset(header):
            raise ValueError('Expected unique columns including ' + ','.join(FIELDS))
        return audit(reader)


def verified_axes(path):
    """Return sign multipliers only for a complete stage 2 match file.

    Recompute agreement from the original CSV. A summary or a successful
    diagnostic command on a subset of sources cannot open the external gate.
    Manual matching, timing and selection of free steps are separate checks.
    """
    spec = Path(__file__).resolve().parents[2] / 'docs/contact/stage2/protocol.json'
    protocol = json.loads(spec.read_text(encoding='utf-8'))
    sources = protocol['axes_required']
    thresholds = dict(count=MIN_INTERVALS, pixels=MIN_PIXELS, cm=MIN_CM,
                      min_deg=ANGLE_RANGE[0], max_deg=ANGLE_RANGE[1])
    if len(sources) != 6 or len(set(sources)) != 6 or protocol['axes'] != thresholds:
        raise ValueError('Inconsistent stage 2 axes protocol')
    reports = {r['source']: r for r in check_csv(path)}
    if set(reports) != set(sources):
        raise ValueError(f'Source mismatch, missing {sorted(set(sources) - reports.keys())}, '
                         f'unexpected {sorted(reports.keys() - set(sources))}')
    unresolved = [s for s in sources if reports[s]['status'] != 'resolved']
    if unresolved:
        raise ValueError(f'Unresolved axes for {unresolved}')
    return {s: {k: reports[s][k] for k in ('y_sign', 'theta_sign')} for s in sources}


def _write(reports, file):
    writer = csv.DictWriter(file, fieldnames=reports[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(reports)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', type=Path, help='New CSV file. Default is standard output.')
    args = parser.parse_args(argv)
    try:
        reports = check_csv(args.input)
        if args.out:
            with args.out.open('x', encoding='utf-8', newline='') as file:
                _write(reports, file)
        else:
            _write(reports, sys.stdout)
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
    return int(any(r['status'] != 'resolved' for r in reports))


if __name__ == '__main__':
    raise SystemExit(main())
