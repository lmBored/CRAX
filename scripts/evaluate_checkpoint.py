"""Evaluate one saved MJX-Warp PPO checkpoint on independent reset seeds."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import jax
import numpy as np
import wandb

from crax import envs
from crax.training import acting
from crax.training.agents.ppo import checkpoint as ppo_checkpoint
from configs.training_config import _json_type, _bool_type
from run_utils import make_vision_network_factory, setup_gpu_environment


def default_eval_seeds() -> list[int]:
    """Return the fixed five-seed evaluation protocol."""
    return [0, 1, 2, 3, 4]


def build_observation_keys(privileged_critic: bool) -> tuple[str, str]:
    """Return policy and value observation keys for a pixel checkpoint."""
    if privileged_critic:
        return '', 'privileged_state'
    return '', ''


def json_safe(value: Any) -> Any:
    """Convert nested NumPy/JAX metric values to JSON-compatible values."""
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        return str(value)
    if array.ndim == 0:
        return array.item()
    return array.tolist()


def _require_online_wandb() -> None:
    """Fail early instead of silently writing an offline evaluation."""
    os.environ.setdefault('WANDB_MODE', 'online')
    if os.environ.get('WANDB_MODE') != 'online':
        raise RuntimeError(
            'Checkpoint evaluation requires WANDB_MODE=online.'
        )
    try:
        logged_in = wandb.api.api_key is not None
    except Exception as exc:  # pragma: no cover - depends on W&B auth setup
        raise RuntimeError('W&B credentials are unavailable.') from exc
    if not logged_in:
        raise RuntimeError(
            'W&B credentials are unavailable; configure WANDB_API_KEY or '
            '~/.netrc before online evaluation.'
        )


def evaluate_checkpoint(
        checkpoint: str,
        level: int,
        eval_seeds: Sequence[int],
        output: str,
        env_name: str = 'safe_pathway_walker2d',
        episode_length: int = 2000,
        num_eval_envs: int = 128,
        vision_camera: str = 'vision',
        vision_height: int = 64,
        vision_width: int = 64,
        vision_frame_stack: int = 1,
        privileged_critic: bool = False,
        env_kwargs: Mapping[str, Any] | None = None,
        use_wandb: bool = True,
        wandb_project: str = 'crax-p3o-pathway',
        wandb_group: str = 'p3o-pathway-eval',
        wandb_name: str | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a checkpoint once for each independent evaluation seed."""
    setup_gpu_environment()

    policy_obs_key, value_obs_key = build_observation_keys(privileged_critic)
    vision_kwargs = {
        'camera': vision_camera,
        'height': vision_height,
        'width': vision_width,
        'obs_mode': 'pixels',
        'frame_stack': vision_frame_stack,
        'nworld': num_eval_envs,
    }
    if privileged_critic:
        vision_kwargs['privileged_obs_key'] = 'privileged_state'

    base_env = envs.get_environment(
        env_name,
        level=level,
        vision=True,
        vision_kwargs=vision_kwargs,
        **dict(env_kwargs or {}),
    )
    wrapped_env = envs.training.wrap(
        base_env, episode_length=episode_length, action_repeat=1,
    )
    from crax.envs.wrappers.pixel_observation_warp import (
        MjwarpPixelObservationWrapper,
    )
    eval_env = MjwarpPixelObservationWrapper(wrapped_env, **vision_kwargs)

    network_factory = make_vision_network_factory(
        'p3o', policy_obs_key=policy_obs_key, value_obs_key=value_obs_key,
    )
    policy = ppo_checkpoint.load_policy(
        Path(checkpoint), network_factory=network_factory, deterministic=True,
    )

    run = None
    if use_wandb:
        _require_online_wandb()
        run = wandb.init(
            project=wandb_project,
            name=wandb_name,
            group=wandb_group,
            job_type='checkpoint-eval',
            config={
                'checkpoint': checkpoint,
                'env_name': env_name,
                'level': level,
                'eval_seeds': list(eval_seeds),
                'num_eval_envs': num_eval_envs,
                'privileged_critic': privileged_critic,
            },
        )

    records = []
    try:
        for eval_seed in eval_seeds:
            evaluator = acting.Evaluator(
                eval_env,
                lambda _params: policy,
                num_eval_envs=num_eval_envs,
                episode_length=episode_length,
                action_repeat=1,
                key=jax.random.PRNGKey(int(eval_seed)),
            )
            metrics = evaluator.run_evaluation(None, {})
            record = {
                'checkpoint': checkpoint,
                'env_name': env_name,
                'level': level,
                'eval_seed': int(eval_seed),
                'privileged_critic': privileged_critic,
                'metrics': json_safe(metrics),
            }
            records.append(record)
            print(json.dumps(record, sort_keys=True))
            if run is not None:
                wandb.log(
                    {
                        f'eval_seed_{eval_seed}/{key}': value
                        for key, value in json_safe(metrics).items()
                        if isinstance(value, (int, float))
                    },
                    step=int(eval_seed),
                )
    finally:
        if run is not None:
            wandb.finish()

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(json_safe(records), indent=2) + '\n')
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Evaluate an MJX-Warp P3O checkpoint on five seeds',
    )
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--level', type=int, choices=[1, 2, 3], required=True)
    parser.add_argument('--eval_seeds', type=int, nargs='+', default=None)
    parser.add_argument('--output', default='evaluation.json')
    parser.add_argument('--env_name', default='safe_pathway_walker2d')
    parser.add_argument('--episode_length', type=int, default=2000)
    parser.add_argument('--num_eval_envs', type=int, default=128)
    parser.add_argument('--vision_camera', default='vision')
    parser.add_argument('--vision_height', type=int, default=64)
    parser.add_argument('--vision_width', type=int, default=64)
    parser.add_argument('--vision_frame_stack', type=int, default=1)
    parser.add_argument('--privileged_critic', action='store_true')
    parser.add_argument('--env_kwargs', type=_json_type, default=None)
    parser.add_argument('--use_wandb', type=_bool_type, default=True)
    parser.add_argument('--wandb_project', default='crax-p3o-pathway')
    parser.add_argument('--wandb_group', default='p3o-pathway-eval')
    parser.add_argument('--wandb_name', default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    evaluate_checkpoint(
        checkpoint=args.checkpoint,
        level=args.level,
        eval_seeds=args.eval_seeds or default_eval_seeds(),
        output=args.output,
        env_name=args.env_name,
        episode_length=args.episode_length,
        num_eval_envs=args.num_eval_envs,
        vision_camera=args.vision_camera,
        vision_height=args.vision_height,
        vision_width=args.vision_width,
        vision_frame_stack=args.vision_frame_stack,
        privileged_critic=args.privileged_critic,
        env_kwargs=args.env_kwargs,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_group=args.wandb_group,
        wandb_name=args.wandb_name,
    )


if __name__ == '__main__':
    main()
