"""Create an isolated workspace for rerunning the archived experiment configs."""
from pathlib import Path
import argparse
import shutil

ROOT = Path(__file__).resolve().parents[1]


def create(target):
    target = Path(target).resolve()
    if target == ROOT or target.exists():
        raise ValueError('Use a new, nonexistent output directory.')
    if target.is_relative_to(ROOT):
        raise ValueError('Place the reproduction directory outside this repository.')
    target.mkdir(parents=True)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
    for name in ['lab3', 'configs', 'tests']:
        shutil.copytree(ROOT / name, target / name, ignore=ignore)
    (target / 'scripts').mkdir()
    for name in ['run_complete.py', 'refine_selection_guard.py', 'verify_pipeline.py',
                 'plot_final_summaries.py', 'plot_report_extensions.py', 'plot_principles.py',
                 'benchmark_predictors.py', 'snapshot_code.py']:
        shutil.copy2(ROOT / 'scripts' / name, target / 'scripts' / name)
    for name in ['requirements.txt', 'requirements-reproduce.txt']:
        shutil.copy2(ROOT / name, target / name)
    (target / 'reports').mkdir()
    shutil.copy2(ROOT / 'reports/report_template.md', target / 'reports/report_template.md')
    (target / 'results').mkdir()
    # Fixed configurations reproduce the reported recipe, rather than repeat
    # adaptive selection using a new run's validation ranking.
    for name in ['combination_selection.json', 'final_selection.json']:
        shutil.copy2(ROOT / 'results' / name, target / 'results' / name)
    (target / 'data').mkdir()
    shutil.copy2(ROOT / 'data/splits.npz', target / 'data/splits.npz')
    print(f'Reproduction workspace: {target}')
    print('No archived runs, checkpoints, test predictions or freeze file copied.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    create(args.directory)


if __name__ == '__main__':
    main()
