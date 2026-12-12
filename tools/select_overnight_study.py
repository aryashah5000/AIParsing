"""Apply the agreed selection rule allowing only the approved cutoff extension.

The original runner remains unchanged to preserve checkpoint provenance.
All comparison fields other than plan.deadline must match exactly.
"""
import argparse
import copy
import datetime
import json
from pathlib import Path

from maskrcnn_benchmark.engine.study_runtime import select_checkpoints


def select(baseline, candidate):
    a, b = copy.deepcopy(baseline['comparison']), copy.deepcopy(candidate['comparison'])
    deadlines = dict(baseline=a['plan'].pop('deadline'), candidate=b['plan'].pop('deadline'))
    if a != b:
        raise ValueError('Training provenance differs beyond the permitted deadline extension')
    if deadlines != dict(baseline='2026-11-20T08:00:00-05:00', candidate='2026-11-19T20:00:00-05:00'):
        raise ValueError('Deadlines do not match the explicitly approved overnight exception')
    for history, variant in ((baseline, 'baseline'), (candidate, 'combined')):
        if history['variant'] != variant:
            raise ValueError('Expected baseline and combined histories')
        if history['plan'] != history['comparison']['plan']:
            raise ValueError('History plan and provenance plan disagree')
        if history['initialization_sha256'] != history['comparison']['initialization_sha256']:
            raise ValueError('History initialization and provenance disagree')
        if history['completed_updates'] != history['plan']['updates']:
            raise ValueError('Both arms must finish the complete budget')
        if [r['iteration'] for r in history['evaluations']] != history['plan']['evaluation_updates']:
            raise ValueError('Every scheduled validation must be complete')
    result = select_checkpoints(baseline['evaluations'], candidate['evaluations'])
    result['approved_operational_exception'] = dict(
        field='plan.deadline', values=deadlines,
        reason='User approved overnight control training on November 19; update budget and training recipe unchanged')
    result['generated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-history', type=Path, required=True)
    parser.add_argument('--candidate-history', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    result = select(json.loads(args.baseline_history.read_text()), json.loads(args.candidate_history.read_text()))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
