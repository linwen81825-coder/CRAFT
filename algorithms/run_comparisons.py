"""Run selected comparison methods. All common training defaults come from base.py."""
import argparse
import subprocess
import sys
from pathlib import Path

DATASETS = ('trec6', 'subj')
METHODS = ('fedmoe_da', 'fedvla_eda', 'fed_moe', 'ddome', 'somfed_adapted')


SWITCH_METHODS = ('ub_smoe_adapted', 'fedemoe_adapted')


def method_options(dataset, method):
    if method in SWITCH_METHODS:
        return []
    return {
        'fedmoe_da': ['--peers', '3', '--temperature', '0.5', '--refresh', '1'],
        'fedvla_eda': [],
        'fed_moe': ['--inner_steps', '10', '--gate_lr', '0.001'],
        'ddome': ['--subset', '3', '--anchor_count', '3'],
        'somfed_adapted': ['--clusters', '6' if dataset == 'trec6' else '2',
                           '--calibration', '256'],
    }[method]


def command(args, dataset, method):
    script = Path(__file__).with_name('trec_baselines.py')
    cmd = [sys.executable, '-u', str(script), '--method', method, '--dataset', dataset,
           '--output_dir', str(Path(args.output_dir)/dataset), '--run_name', method]
    if args.dataset_root:
        cmd.extend(['--dataset_root', args.dataset_root])
    if method == 'ddome' and args.encoder:
        cmd.extend(['--encoder', args.encoder])
    if args.preset == 'source' and method == 'somfed_adapted':
        cmd.extend(method_options(dataset, method))
    if args.preset == 'v2':
        cmd.extend(method_options(dataset, method))
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--methods', nargs='+', choices=METHODS + SWITCH_METHODS, default=METHODS)
    parser.add_argument('--preset', choices=['source', 'v2', 'original'], default='source')
    parser.add_argument('--output_dir', default='outputs/source_comparisons')
    parser.add_argument('--dataset_root')
    parser.add_argument('--encoder')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    failed = []
    for dataset in dict.fromkeys(args.datasets):
        for method in dict.fromkeys(args.methods):
            cmd = command(args, dataset, method)
            print(' '.join(cmd), flush=True)
            if not args.dry_run and subprocess.run(cmd).returncode:
                failed.append(f'{dataset}/{method}')
                print('Failed:', failed[-1], file=sys.stderr, flush=True)
    if failed:
        raise SystemExit('Failed jobs: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
