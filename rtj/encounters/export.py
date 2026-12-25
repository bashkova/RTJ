"""Export aggregates with no identities, individual event values or video names."""
import csv
from pathlib import Path
import shutil
import sys


def export(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name in ['T1', 'T2', 'T8', 'T9', 'census', 'wall_bounds', 'resolution', 'conditional']:
        shutil.copyfile(source / (name+'.csv'), dest / (name+'.csv'))
    for name in ('T6', 'T7'):
        with (source/(name+'.csv')).open() as f, (dest/(name+'.csv')).open('w', newline='') as g:
            data = csv.DictReader(f)
            fields = ('contact isolation width zone kind transitions starts isolated known pairs robots '
                      'cw ccw max_robot max_series profiles_rate sectors sector_0 sector_1 sector_2 '
                      'sector_3 sector_4 sector_5 third_rate J known_rate selection power false_positive status'
                      if name == 'T6' else
                      'scope zone kind exposure_stages robot_min isolated_obs known_obs target_compared '
                      'freq_obs freq_m0_mean freq_m0_p05 freq_m0_median freq_m0_p95 '
                      'censored_count_obs third_count_obs p p_yield').split()
            writer = csv.DictWriter(g, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            for row in data:
                writer.writerow({k: row[k] for k in fields})


if __name__ == '__main__':
    export(Path(sys.argv[1]), Path(sys.argv[2]))
