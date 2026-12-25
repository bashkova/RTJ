"""Generate and validate the stage 2a pilot before recording. No observed data are read."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import itertools
import json
from pathlib import Path

SEED = 20261224  # Original identity and run order, retained after review.
ANGLE_SEED = 20261225
STEP = 15
MIN_K = 12
MIN_J_MIXED = 8
N = 5
ROSTER = [f'{letter}{i+1}' for letter in 'CA' for i in range(N)]
TYPES = ('cw+ccw', 'cw+cw', 'ccw+ccw')


def mix(key):
    return sha256(f'{SEED}/{key}'.encode('ascii')).digest()


def draw_angle(key):
    """Uniform on the 24 template marks. Separate from the ordering seed."""
    nonce = 0
    while True:
        digest = sha256(f'{ANGLE_SEED}/{key}/{nonce}'.encode('ascii')).digest()
        for byte in digest:
            if byte < 240:
                return STEP * (byte % 24)
        nonce += 1


def assign_angles(plan):
    for row in plan["singles"]:
        key = 'center' if row['arm'] == 'center' else 'wall'
        angle = draw_angle(f"{key}/{row['slot']}")
        row.update(template_turn_deg=0, theta_a_local_deg=angle, theta_a_deg=angle)
    for row in plan["pairs"]:
        turn = row["midpoint_deg"]
        row["template_turn_deg"] = turn
        for pos in ("a", "b"):
            local = draw_angle(f"{row['run']}/{pos}")
            row[f"theta_{pos}_local_deg"] = local
            row[f"theta_{pos}_deg"] = (turn + local) % 360


def make_rows():
    # A slot has the lower unwrapped polar angle. C means CW, A means CCW.
    by_block = defaultdict(list)

    def put(block, fold, kind, a, b):
        by_block[block].append(dict(pair_type=kind, slot_a=a, slot_b=b,
                                    fold=fold+1, pair_id='-'.join(sorted((a, b)))))

    for a, c in itertools.permutations(range(N), 2):
        put((2*a + 4*c) % N, (3*(a+c)) % N, TYPES[0], f'A{a+1}', f'C{c+1}')
    for letter, kind in zip('CA', TYPES[1:]):
        for i, j in itertools.combinations(range(N), 2):
            fold = (3*(i+j)) % N
            a, b = f'{letter}{i+1}', f'{letter}{j+1}'
            if mix(a+b)[0] % 2:
                a, b = b, a
            put(fold, fold, kind, a, b)
            put((fold+1) % N, fold, kind, b, a)
    rows = []
    previous = set()
    for block in range(N):
        for trial in range(100000):
            order = sorted(by_block[block], key=lambda x: mix(f'{block}/{trial}/{x["pair_id"]}'))
            last = previous
            for row in order:
                current = {row['slot_a'], row['slot_b']}
                if current & last:
                    break
                last = current
            else:
                previous = last
                break
        else:
            raise RuntimeError('No sequence without back-to-back reuse')
        for index, row in enumerate(order):
            rows.append(dict(run=f'P{len(rows)+1:02}', block=block+1, order=index+1,
                             midpoint_deg=72*block, **row))
    return rows


def singles():
    rows = []
    for arm in ('center', 'wall_train', 'wall_holdout'):
        for slot in sorted(ROSTER, key=lambda x: mix(arm+'/'+x)):
            rows.append(dict(run=f'S{len(rows)+1:02}', slot=slot, arm=arm,
                             duration_s=60, expected_spin='cw' if slot[0]=='C' else 'ccw'))
    return rows


def validate(plan):
    p, s = plan['pairs'], plan['singles']
    if not __debug__:
        raise RuntimeError("Run without -O so that all validations are active.")
    assert plan['pwm'] == 20 and plan['fps'] == 50 and plan['pilot_model'] == 'M0'
    assert plan['angle_seed'] == ANGLE_SEED and plan['seed'] == SEED
    assert plan['gate']['known_per_type'] == MIN_K
    assert plan['gate']['direction'] == dict(
        pair_type='cw+ccw', min_unilateral=MIN_J_MIXED, requires_all_k=True,
        below_threshold='descriptive_only_no_main_direction_study')
    assert len(p)==60 and len(s)==30
    wall = {}
    for row in s+p:
        turn = row['template_turn_deg']
        assert turn == row.get('midpoint_deg', 0)
        for pos in ('ab' if 'slot_b' in row else 'a'):
            key = (f"{row['run']}/{pos}" if 'slot_b' in row else
                   ("center" if row['arm']=='center' else "wall") + "/" + row["slot"])
            local = row[f'theta_{pos}_local_deg']
            assert local in range(0, 360, STEP) and local == draw_angle(key)
            assert row[f'theta_{pos}_deg'] == (local + turn) % 360
        if row.get('arm') == 'wall_train':
            wall[row['slot']] = row['theta_a_deg']
        if row.get('arm') == 'wall_holdout':
            assert wall[row['slot']] == row['theta_a_deg']
    assert len(wall) == 10
    assert len({r['run'] for r in p+s})==90
    assert Counter((r['slot'],r['arm']) for r in s)==Counter(
        itertools.product(ROSTER, ('center','wall_train','wall_holdout')))
    assert Counter(v for r in p for v in (r['slot_a'],r['slot_b']))=={x:12 for x in ROSTER}
    for key in ('fold','block'):
        assert Counter((r[key],r['pair_type']) for r in p)=={
            (i,k):4 for i in range(1,6) for k in TYPES}
    for left,right in zip(p,p[1:]):
        assert not {left['slot_a'],left['slot_b']} & {right['slot_a'],right['slot_b']}
    groups=defaultdict(list)
    for r in p:
        a,b=r['slot_a'],r['slot_b']
        assert a!=b and r['pair_id']=='-'.join(sorted((a,b)))
        assert a[0]+b[0]==dict(zip(TYPES,('AC','CC','AA')))[r['pair_type']]
        groups[r['pair_id']].append(r)
    assert len(groups)==40
    for g in groups.values():
        assert len({r['fold'] for r in g})==1
        if g[0]['pair_type']==TYPES[0]:
            assert len(g)==1
        else:
            assert len(g)==2 and g[0]['block']!=g[1]['block']
            assert g[0]['slot_a']==g[1]['slot_b'] and g[0]['slot_b']==g[1]['slot_a']
    for robot in ROSTER:
        mine=[r for r in p if robot in (r['slot_a'],r['slot_b'])]
        assert sum(r['pair_type']==TYPES[0] for r in mine)==4
        assert sum(r['slot_a']==robot for r in mine if r['pair_type']!=TYPES[0])==4


def make_plan():
    plan=dict(status='протокол пилота, до съёмки', revision='2026-12-25',
              seed=SEED, angle_seed=ANGLE_SEED, angle_step_deg=STEP,
              angle_reference='global +x, CCW positive; global=(local+template_turn) mod 360',
              angle_tolerance_deg=7.5, pwm=20, fps=50, pilot_model='M0',
              additional_wall_term=False, additional_pair_term=False,
              arena_diameter_cm=40, robot_diameter_cm=4.87,
              geometry_tolerance_D=0.05, wall_strip_D=0.25, contact_D=1.10,
              sample_step_s=0.2, contact_start_limit_s=15, outcome_window_s=5,
              minimum_preroll_s=1, max_release_lag_frames=1, max_technical_repeats=1,
              placement_frame="last frame before release",
              orientation_axis="center to midpoint of decoded top marker edge",
              tracking=dict(min_wall_fraction=0.90, max_wall_deficit_pp=5, max_omega_error_pct=10),
              gate=dict(known_per_type=MIN_K, planned_per_type=20, require_all_types=True,
                        known=['slot_a', 'slot_b', 'both', 'neither'], first_contact='wall',
                        direction=dict(pair_type='cw+ccw', min_unilateral=MIN_J_MIXED,
                                       requires_all_k=True,
                                       below_threshold='descriptive_only_no_main_direction_study')),
              planned_session_hours=[3,4], simulation_replicates=500,
              gap_to_wall_D=0.1,initial_chord_D=1.5,pair_recording_s=20,
              order=['center','wall_train','pairs','wall_holdout'],
              singles=singles(),pairs=make_rows())
    assign_angles(plan)
    validate(plan)
    return plan


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='write pilot plan next to this file')
    opts=parser.parse_args()
    file=Path(__file__).with_name('plan.json')
    proposal=make_plan()
    if opts.write:
        file.write_text(json.dumps(proposal,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    saved=json.loads(file.read_text(encoding='utf-8'))
    validate(saved)
    if saved!=proposal:
        raise ValueError('Saved schedule differs from the deterministic proposal')
    print('PWM 20, M0, 30 singles, 60 pair trials, 150 orientations, 40 pair IDs, 5 blocks, 5 folds. OK')
