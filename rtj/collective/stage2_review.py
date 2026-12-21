"""Reproduce the internal addendum, or request the one-time registered external pass."""
import argparse
from pathlib import Path
from .stage1 import HERE
from rtj.io.sweeps import ARCHIVES, download
from .wall_current import freeze, read_protocol

ROOT = HERE/'runs/collective'


def internal(data,fields,out):
    from .stage2_v2 import build
    from . import flux_pairs, flux_bandwidth, flux_replication, flux_review_plots
    read_protocol()
    download(data)
    if not fields.exists() and fields == ROOT/'stage2_v2/fields':
        if not build(data, fields.parent):
            raise RuntimeError('K2 failed')
    freeze(fields, out)
    flux_replication.run(fields,out)
    flux_pairs.run(data,fields,out)
    flux_bandwidth.run(data,fields,out)
    flux_review_plots.plot_internal(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'stage2_review')
    parser.add_argument('--data',type=Path,default=ARCHIVES)
    parser.add_argument('--fields',type=Path,default=ROOT/'stage2_v2/fields')
    parser.add_argument('--external-after-acceptance', action='store_true',
                        help='One locked pass from registered models, no model selection')
    args = parser.parse_args()
    if args.external_after_acceptance:
        from .external_current import evaluate
        evaluate(args.out/'external')
    else:
        internal(args.data,args.fields,args.out)


if __name__ == '__main__':
    main()
