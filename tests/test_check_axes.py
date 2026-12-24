"""Synthetic matched video intervals only. No robot data are opened."""
import csv

import pytest

from rtj.contact.check_axes import FIELDS, audit, check_csv, main


def _rows(source='arena α', y_sign=-1, theta_sign=-1):
    rows = []
    for i, d in enumerate((1, -1, 1)):
        rows.append(dict(source=source, id='A', frame0=i * 9, frame1=i * 9 + 5,
                         x0_px=100, y0_px=130, x1_px=100 + 6 * d, y1_px=130 - 8 * d,
                         video_ccw_deg=20 * d,
                         x0=-3, y0=4, x1=-3 + .3 * d, y1=4 + y_sign * .4 * d,
                         track_deg=theta_sign * d * (20. - 360.)))
    return rows


@pytest.mark.parametrize('y,theta', [(1, 1), (-1, -1), (-1, 1), (1, -1)])
def test_signs_use_deltas_image_y_and_wrapped_degrees(y, theta):
    rows = _rows(y_sign=y, theta_sign=theta)
    rows[0]['video_ccw_deg'] = -340.
    report, = audit(rows[::-1])
    assert report['status'] == 'resolved'
    assert report['y_sign'] == y and report['theta_sign'] == theta
    assert report['n_x'] == report['n_y'] == report['n_theta'] == 3
    assert report['x_plus'] == 3 and report['x_minus'] == 0
    assert report['theta_minus'] == (3 if theta < 0 else 0)


@pytest.mark.parametrize('column,delta,reason', [
    ('x1_px', 104.99, 'insufficient_x'), ('x1', -2.91, 'insufficient_x'),
    ('y1', 4.08, 'insufficient_y'), ('y1_px', 126, 'insufficient_y'),
    ('video_ccw_deg', -9., 'insufficient_theta'), ('track_deg', -151., 'insufficient_theta'),
    ('track_deg', 180., 'insufficient_theta'), ('track_deg', -360., 'insufficient_theta'),
    ('x1_px', 90., 'conflict_x'), ('y1', 4.3, 'conflict_y'),
    ('video_ccw_deg', -20., 'conflict_theta')])
def test_each_channel_needs_support_and_unanimity(column, delta, reason):
    rows = _rows()
    rows[0][column] = delta
    result, = audit(rows)
    assert result['status'] == 'unknown'
    assert result['reason'] == reason
    assert result['y_sign'] == result['theta_sign'] == ''


def test_thresholds_inclusive():
    rows = _rows()
    rows[0].update(x0=0., x1=.1, y0=0., y1=-.1, x1_px=105., y1_px=125.,
                   video_ccw_deg=10., track_deg=-10.)
    rows[1].update(video_ccw_deg=-150., track_deg=150.)
    assert audit(rows)[0]['status'] == 'resolved'


def test_mirrored_x_invalidates_only_its_source():
    mirrored = _rows('mirror')
    for row in mirrored:
        row['x0'], row['x1'] = row['x1'], row['x0']
    valid, bad, short = audit(mirrored + _rows('A') + _rows('sparse')[:2])
    assert valid['status'] == 'resolved'
    assert bad['status'] == 'unknown' and bad['reason'] == 'mirrored_x'
    assert short['status'] == 'unknown' and short['n_x'] == 2


def test_closed_intervals_and_disagreement_even_among_overlaps():
    rows = _rows()
    rows[1].update(frame0=5, frame1=12)
    result, = audit(rows)
    assert result['n_theta'] == 2 and result['theta_minus'] == 3
    assert result['status'] == 'unknown'
    rows[1]['id'] = 'B'  # A separate robot can contribute at the same time.
    rows.append(dict(rows[0], frame0=1, track_deg=21.))
    again, = audit(rows)
    assert again['n_theta'] == 3 and again['theta_plus'] == 1
    assert again['reason'] == 'conflict_theta'


def test_count_maximum_disjoint_intervals_independent_of_order():
    rows = _rows()
    rows.insert(0, dict(rows[0], frame1=100))
    report, = audit(rows)
    assert report['n_x'] == 3 and report['x_plus'] == 4
    assert report['status'] == 'resolved'


@pytest.mark.parametrize('column,value', [('frame0', -1), ('frame1', 0), ('frame1', 3.2),
                                         ('x1_px', float('nan')), ('y1', float('inf')),
                                         ('track_deg', '-inf'), ('id', ''), ('source', ' ')])
def test_malformed_input_is_not_silently_removed(column, value):
    rows = _rows()
    rows[0][column] = value
    with pytest.raises(ValueError, match='Row 2'):
        audit(rows)


def test_empty_and_duplicate_intervals():
    with pytest.raises(ValueError, match='No matched'):
        audit([])
    rows = _rows()
    rows[0]['id'] = '07'
    with pytest.raises(ValueError, match='duplicate'):
        audit(rows + [dict(rows[0], id=7)])


def test_csv_input_and_cli_status(tmp_path, capsys):
    file = tmp_path / 'matches.csv'
    out = tmp_path / 'report.csv'

    def write(rows):
        with file.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    write(_rows('video, 1'))
    assert check_csv(file)[0]['source'] == 'video, 1'
    assert main([str(file), '--out', str(out)]) == 0
    with out.open(encoding='utf-8') as stream:
        assert next(csv.DictReader(stream))['theta_sign'] == '-1'
    write(_rows()[:2])
    assert main([str(file)]) == 1
    assert 'unknown' in capsys.readouterr().out
    file.write_text('source,id,id\n', encoding='utf-8')
    with pytest.raises(SystemExit) as exc:
        main([str(file)])
    assert exc.value.code == 2


def test_protocol_requires_exactly_six_resolved_sources(tmp_path):
    from rtj.contact.check_axes import verified_axes

    # Synthetic timing, displacements and angles, independent of the manifest.
    sources = ('N40_PWM20_D40', 'N40_PWM20_D41', 'N30_PWM10_D41',
               'N40_PWM10_D40', 'N40_PWM10_D41', 'N1_PWM10')
    rows = [r for s in sources for r in _rows(s, -1, 1 if s == 'N1_PWM10' else -1)]
    path = tmp_path / 'matches.csv'

    def verify(sample):
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(sample)
        return verified_axes(path)

    mapping = verify(rows[::-1])
    assert mapping == {s: {'y_sign': -1, 'theta_sign': 1 if s == 'N1_PWM10' else -1}
                       for s in sources}
    for bad in (rows[3:], rows + _rows('extra'), rows[3:] + _rows('wrong')):
        with pytest.raises(ValueError, match='Source mismatch'):
            verify(bad)
    with pytest.raises(ValueError, match='Unresolved axes.*N1_PWM10'):
        verify(rows[:-1])
    with pytest.raises(ValueError, match='Unresolved axes.*N40_PWM20_D40'):
        verify([dict(rows[0], x1_px=90)] + rows[1:])


def test_native_free_triples_check_every_frame_and_all_ids():
    import numpy as np
    from rtj.contact.free_anchors import free_anchors

    d, radius, stride = 4.87, 17.565, 4
    pos = np.zeros((23, 3, 2))
    pos[:, 0, 0] = 1.5 * d
    pos[:, 2, 1] = -radius  # A distant neighbour at the wall does not disqualify focal ID 1.
    valid = np.ones(pos.shape[:2], dtype=bool)

    def anchor():
        return free_anchors(pos, valid, radius, stride, 1).tolist()

    assert anchor() == [4, 8, 12, 16]
    assert free_anchors(pos, valid, radius, stride, 2).size == 0
    valid[8, 2] = False  # Includes the endpoints of both steps.
    assert anchor() == [16]
    valid[8, 2] = True
    pos[5, 0, 0] -= 1e-5  # A neighbour comes close only between samples.
    assert anchor() == [12, 16]
    pos[5, 0, 0] = np.nan
    assert anchor() == [12, 16]
    pos[5, 0, 0] = 1.5 * d
    pos[17, 1, 1] = radius - d
    assert anchor() == [4, 8, 12]
    pos[17, 1, 1] -= 1e-5
    assert anchor() == [4, 8, 12, 16]


def test_native_free_triples_solo_and_short_recording():
    import numpy as np
    from rtj.contact.free_anchors import free_anchors

    pos = np.zeros((13, 1, 2))
    valid = np.ones((13, 1), dtype=bool)
    assert free_anchors(pos, valid, 18., 1, 0).tolist() == list(range(1, 12))
    assert free_anchors(pos, valid, 18., 6, 0).tolist() == [6]
    assert free_anchors(pos, valid, 18., 7, 0).size == 0
    assert free_anchors(pos, ~valid, 18., 1, 0).size == 0
    for args in ((valid, 18., 0, 0), (valid, 18., 1, 1), (valid, np.nan, 1, 0),
                 (valid, 18., 2.5, 0), (valid[:, 0], 18., 1, 0), (valid * np.nan, 18., 1, 0)):
        with pytest.raises(ValueError):
            free_anchors(pos, *args)
