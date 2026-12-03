"""Read-only source audit; no fitting and no alteration of supplied results."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent

def rows(base, name):
    with (base / name).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'real_attachments')
    parser.add_argument('--out-dir', type=Path, default=PAPER / 'results')
    args = parser.parse_args()
    base = args.data_dir.expanduser() / 'C_efficiency_evolution'
    out = args.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    c1 = rows(base, 'leaderboard_cleaned.csv')
    c5 = rows(base, 'loss_benchmark_bridge.csv')
    c6 = rows(base, 'loss_benchmark_bridge_expanded.csv')
    index = defaultdict(list)
    for row in c1:
        index[row['Model']].append(row)
    pairs = [('LB_IFEval', 'IFEval'), ('LB_BBH', 'BBH'), ('LB_MATH', 'MATH Lvl 5'),
             ('LB_GPQA', 'GPQA'), ('LB_MUSR', 'MUSR'), ('LB_MMLU_PRO', 'MMLU-PRO')]
    records = []
    for row in c6:
        candidates = index.get(row['Model'], [])
        errors = [max(abs(float(row[a]) - float(other[b])) for a, b in pairs) for other in candidates]
        records.append({'model': row['Model'], 'comparability': row['Loss_Comparability'],
                        'c1_name_matches': len(candidates),
                        'closest_c1_max_task_difference': min(errors) if errors else None,
                        'loss_source_mentions_training_loss': 'training loss' in row['Loss_Source'].lower()})
    legacy = {row['Model']: row for row in c5}
    version_differences = []
    for row in c6:
        if row['Model'] in legacy:
            old = legacy[row['Model']]
            shared = [name for name in ['Val_Loss', 'LB_Average'] + [a for a, _ in pairs]
                      if name in old and old[name] and row[name]]
            difference = max((abs(float(old[name])-float(row[name])) for name in shared), default=0)
            version_differences.append({'model': row['Model'], 'max_shared_field_difference': difference})

    summary = {
        'C6_rows': len(c6),
        'C6_models_with_C1_name': sum(r['c1_name_matches'] > 0 for r in records),
        'C6_models_with_matching_C1_six_scores': sum(r['closest_c1_max_task_difference'] is not None and r['closest_c1_max_task_difference'] < 1e-8 for r in records),
        'C6_models_with_C1_ambiguous_name': sum(r['c1_name_matches'] > 1 for r in records),
        'max_closest_C1_score_difference': max(r['closest_c1_max_task_difference'] for r in records if r['closest_c1_max_task_difference'] is not None),
        'C6_loss_source_mentions_training_loss': sum(r['loss_source_mentions_training_loss'] for r in records),
        'C5_C6_shared_models': len(version_differences),
        'C5_C6_shared_models_with_numeric_differences': sum(r['max_shared_field_difference'] > 1e-8 for r in version_differences),
        'C5_C6_max_shared_field_difference': max(r['max_shared_field_difference'] for r in version_differences),
        'method': 'Exact full model-name links; all six task scores cross-checked, nearest same-name evaluation used only for audit; no data replacement or new model fit.'
    }
    for name, data in [('q4_bridge_source_audit.csv', records), ('q4_C5_C6_crosscheck.csv', version_differences)]:
        with (out / name).open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (out / 'q4_bridge_audit_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
