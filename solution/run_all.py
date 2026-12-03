"""Run the four-part analysis or verify the saved results."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {
    'quality': 'q1_quality.py',
    'mixture': 'q1_mixture.py',
    'scaling': 'q2_scaling.py',
    'optimization': 'q3_optimize.py',
    'evolution': 'q4_evolution.py',
    'figures': 'plot_results.py',
    'report': 'build_report.py',
    'verify': 'verify_results.py',
}
ATTACHMENT_GROUPS = {
    'quality': ('A_data_value',),
    'mixture': ('A_data_value',),
    'scaling': ('B_scaling_laws',),
    'optimization': ('C_efficiency_evolution',),
    'evolution': ('C_efficiency_evolution',),
    'figures': ('B_scaling_laws', 'C_efficiency_evolution'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stages', nargs='+', choices=STAGES, default=list(STAGES))
    parser.add_argument('--data-dir', type=Path, help='path to the real_attachments folder')
    args = parser.parse_args()
    data_dir = args.data_dir or Path(
        os.environ.get('LLM_COMPUTE_DATA_DIR') or ROOT.parent / 'real_attachments'
    )
    data_dir = data_dir.expanduser().resolve()
    required = {group for stage in args.stages for group in ATTACHMENT_GROUPS.get(stage, ())}
    missing = sorted(group for group in required if not (data_dir / group).is_dir())
    if missing:
        parser.error(f'Missing {", ".join(missing)} in {data_dir}. Set --data-dir or see data/README.md.')

    env = dict(os.environ, LLM_COMPUTE_DATA_DIR=str(data_dir))
    start = time.monotonic()
    for stage in args.stages:
        print(f'\nRunning {stage}: {STAGES[stage]}', flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / STAGES[stage])], cwd=ROOT, env=env, check=True
        )
    print(f'Completed requested stages in {time.monotonic() - start:.1f}s')


if __name__ == '__main__':
    main()
