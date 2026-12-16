"""Run all six stages in diagnostic mode. There is no acceptance mode."""
import os


def main():
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ.setdefault('PYTHONHASHSEED', '0')
    from rtj.rule import (checks, config, encounters, own, placebo, report, search,
                          simulate, tracks, view)
    folder = config.run_path()
    tracks.run(folder)
    own.run(folder)
    encounters.run(folder)
    valid = checks.preliminary(folder, training=True)
    placebo.run(folder)
    if not valid:
        print("Time-shift control did not clear the radial check. "
              "All equations and simulations below are exploratory.", flush=True)
    search.run(folder)
    checks.run(folder)
    simulate.run(folder)
    report.run(folder)
    view.run(folder)


if __name__ == '__main__':
    main()
