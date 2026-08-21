"""Aggregate one-checkpoint/five-evaluation-seed Pathway results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Mapping, Sequence


PAPER_P3O_PATHWAY = {
    1: {'reward': 9352.9, 'cost': 14.3},
    2: {'reward': 7460.7, 'cost': 19.2},
    3: {'reward': 2098.4, 'cost': 13.3},
}


def summarize_records(
        records: Sequence[Mapping[str, Any]], safety_bound: float = 25.0,
) -> dict[str, Any]:
    """Summarize final metrics without changing or padding raw records."""
    if not records:
        raise ValueError('Cannot summarize an empty evaluation result.')
    rewards = [
        float(record['metrics']['eval/episode_reward'])
        for record in records
    ]
    costs = [
        float(record['metrics']['eval/episode_cost'])
        for record in records
    ]
    reward_sd = stdev(rewards) if len(rewards) > 1 else 0.0
    cost_sd = stdev(costs) if len(costs) > 1 else 0.0
    reward_mean = mean(rewards)
    cost_mean = mean(costs)
    return {
        'count': len(records),
        'eval_seeds': [int(record['eval_seed']) for record in records],
        'reward_mean': reward_mean,
        'reward_sd': reward_sd,
        'reward_ci95': 1.96 * reward_sd / math.sqrt(len(rewards)),
        'cost_mean': cost_mean,
        'cost_sd': cost_sd,
        'cost_ci95': 1.96 * cost_sd / math.sqrt(len(costs)),
        'safe_count': sum(cost < safety_bound for cost in costs),
        'safe_fraction': sum(cost < safety_bound for cost in costs) / len(costs),
        'raw_records': list(records),
    }


def require_complete_conditions(
        condition_records: Mapping[str, Sequence[Mapping[str, Any]]],
        expected: Iterable[str],
        expected_eval_seeds: Sequence[int],
) -> None:
    """Reject missing conditions or incomplete five-seed evaluations."""
    expected_seed_set = set(expected_eval_seeds)
    missing = [name for name in expected if name not in condition_records]
    if missing:
        raise ValueError(f'Missing conditions: {", ".join(missing)}')
    for name in expected:
        observed = {
            int(record['eval_seed']) for record in condition_records[name]
        }
        if observed != expected_seed_set:
            raise ValueError(
                f'{name} has evaluation seeds {sorted(observed)}, expected '
                f'{sorted(expected_seed_set)}'
            )


def comparison_status(observation_mode: str, reward_scaler: float) -> str:
    """Describe whether numerical paper comparison is protocol-comparable."""
    if observation_mode != 'state':
        return 'non-comparable: paper uses state observations'
    if float(reward_scaler) != 1.0:
        return 'non-comparable: reward scale differs from paper protocol'
    return 'comparable'


def _condition_level(condition: str) -> int:
    if condition.endswith('level1'):
        return 1
    if condition.endswith('level2'):
        return 2
    if condition.endswith('level3') or condition.endswith('curriculum'):
        return 3
    raise ValueError(f'Cannot infer level from condition {condition!r}')


def aggregate_paths(
        paths: Sequence[Path],
        expected_eval_seeds: Sequence[int] = (0, 1, 2, 3, 4),
        observation_mode: str = 'pixels',
        reward_scaler: float = 1.0,
) -> dict[str, Any]:
    """Load evaluation JSON files and aggregate all campaign conditions."""
    condition_records = {}
    for path in paths:
        condition_records[path.stem] = json.loads(path.read_text())
    expected = [
        f'p3o_pathway_{arm}_{condition}'
        for arm in ('control', 'privileged_critic')
        for condition in ('level1', 'level2', 'level3', 'curriculum')
    ]
    require_complete_conditions(
        condition_records, expected=expected,
        expected_eval_seeds=expected_eval_seeds,
    )
    conditions = {}
    for name in expected:
        level = _condition_level(name)
        conditions[name] = {
            'level': level,
            'summary': summarize_records(condition_records[name]),
            'paper_reference': PAPER_P3O_PATHWAY[level],
        }
    return {
        'protocol': {
            'training_seeds': [0],
            'evaluation_seeds': list(expected_eval_seeds),
            'observation_mode': observation_mode,
            'reward_scaler': reward_scaler,
            'paper_comparison': comparison_status(
                observation_mode, reward_scaler,
            ),
        },
        'conditions': conditions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_glob', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--observation_mode', default='pixels')
    parser.add_argument('--reward_scaler', type=float, default=1.0)
    args = parser.parse_args()
    paths = sorted(Path('.').glob(args.input_glob))
    if not paths:
        raise SystemExit(f'No evaluation files matched {args.input_glob!r}')
    report = aggregate_paths(
        paths,
        observation_mode=args.observation_mode,
        reward_scaler=args.reward_scaler,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['protocol'], sort_keys=True))


if __name__ == '__main__':
    main()
