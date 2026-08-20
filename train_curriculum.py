#!/usr/bin/env python
"""Curriculum training across difficulty levels.

This script trains an agent sequentially across multiple difficulty levels,
with the policy warm-started from the previous level.

"""

import functools
import os
from datetime import datetime
from pathlib import Path

import wandb

from crax import envs
from crax.training import curriculum
from configs.training_config import build_base_parser
from run_utils import (
    setup_gpu_environment, get_algorithm_train_fn, filter_kwargs_for_fn,
    custom_progress_fn, record_episode_video, make_vision_network_factory,
)


def build_mjwarp_vision_kwargs(
        camera: str,
        height: int,
        width: int,
        frame_stack: int,
        privileged_critic: bool,
        num_envs: int,
        num_eval_envs: int,
):
    """Build render kwargs with independent train/eval world counts."""
    common = {
        'camera': camera,
        'height': height,
        'width': width,
        'obs_mode': 'pixels',
        'frame_stack': frame_stack,
    }
    if privileged_critic:
        common['privileged_obs_key'] = 'privileged_state'
    train_kwargs = {**common, 'nworld': num_envs}
    eval_kwargs = {**common, 'nworld': num_eval_envs}
    return train_kwargs, eval_kwargs


def make_mjwarp_curriculum_components(num_envs: int, num_eval_envs: int):
    """Create an MJX-Warp stage factory and matching train wrapper."""
    current = {
        'eval_env': None,
        'train_vision_kwargs': None,
        'eval_vision_kwargs': None,
    }

    def environment_factory(env_name, level, env_creation_kwargs):
        creation_kwargs = dict(env_creation_kwargs)
        vision = creation_kwargs.pop('vision', False)
        base_vision_kwargs = creation_kwargs.pop('vision_kwargs', {}) or {}
        env_kwargs = creation_kwargs.pop('env_kwargs', {}) or {}
        if not vision:
            train_env = envs.get_environment(
                env_name, level=level, **env_kwargs, **creation_kwargs,
            )
            eval_env = envs.get_environment(
                env_name, level=level, **env_kwargs, **creation_kwargs,
            )
            current.update(
                eval_env=eval_env,
                train_vision_kwargs=None,
                eval_vision_kwargs=None,
            )
            return train_env, eval_env

        train_vision_kwargs = {
            **base_vision_kwargs, 'nworld': num_envs,
        }
        eval_vision_kwargs = {
            **base_vision_kwargs, 'nworld': num_eval_envs,
        }
        train_env = envs.get_environment(
            env_name,
            level=level,
            vision=True,
            vision_kwargs=train_vision_kwargs,
            **env_kwargs,
            **creation_kwargs,
        )
        eval_env = envs.get_environment(
            env_name,
            level=level,
            vision=True,
            vision_kwargs=eval_vision_kwargs,
            **env_kwargs,
            **creation_kwargs,
        )
        current.update(
            eval_env=eval_env,
            train_vision_kwargs=train_vision_kwargs,
            eval_vision_kwargs=eval_vision_kwargs,
        )
        return train_env, eval_env

    def wrap_env_fn(
            env, episode_length, action_repeat, randomization_fn=None,
    ):
        vision_kwargs = (
            current['eval_vision_kwargs']
            if env is current['eval_env']
            else current['train_vision_kwargs']
        )
        wrapped = envs.training.wrap(
            env,
            episode_length=episode_length,
            action_repeat=action_repeat,
            randomization_fn=randomization_fn,
        )
        if vision_kwargs is None:
            return wrapped
        from crax.envs.wrappers.pixel_observation_warp import (
            MjwarpPixelObservationWrapper,
        )
        return MjwarpPixelObservationWrapper(wrapped, **vision_kwargs)

    return environment_factory, wrap_env_fn


def main():
    parser = build_base_parser(description='Curriculum training across difficulty levels')
    parser.add_argument('--levels', type=int, nargs='+', default=[1, 2, 3], help='Difficulty levels to train on')
    config = parser.parse_args()

    alg_name = config.alg
    env_name = config.env_name
    use_wandb = config.use_wandb

    # Setup GPU environment
    setup_gpu_environment()

    # Run training for each seed
    for seed in config.seeds:
        # Create curriculum stages
        stages = curriculum.create_difficulty_curriculum(
            env_name=env_name,
            levels=config.levels,
            steps_per_level=int(config.num_timesteps // len(config.levels)),
        )

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')

        cli_cfg = vars(config)
        runtime_cfg = {"seed": seed, "timestamp": timestamp}
        cfg = {**cli_cfg, **runtime_cfg}
        run_name = f"{env_name}_curriculum_{alg_name}_seed{seed}_{timestamp}"

        print(f"\n{'=' * 50}")
        print(f"Running experiment {run_name}")
        print(f"{'=' * 50}\n")
        print(f"\nCurriculum stages:")
        for i, stage in enumerate(stages):
            print(f"  {i + 1}. {stage.env_name}: {stage.num_steps:,} steps")

        if use_wandb:
            # Prepare wandb config
            wandb_config = cfg.copy()
            wandb.init(
                project=config.wandb_project,
                name=run_name,
                id=run_name,
                config=wandb_config,
                group=config.wandb_group if config.wandb_group else env_name,
                job_type=alg_name,
                tags=config.wandb_tags,
            )

        if config.store_model:
            root_dir = Path(__file__).parent.resolve()
            ckpt_root = root_dir / config.model_dir / run_name
            os.makedirs(ckpt_root, exist_ok=True)
            cfg["save_checkpoint_path"] = ckpt_root

        # Setup metrics collection
        progress_fn = functools.partial(custom_progress_fn, use_wandb=use_wandb, verbose=not config.quiet)

        # Get the appropriate training function
        train_fn_base = get_algorithm_train_fn(alg_name)
        train_kwargs = filter_kwargs_for_fn(train_fn_base, cfg)

        # Add vision support
        if config.vision:
            vision_kwargs = dict(
                camera=config.vision_camera,
                height=config.vision_height,
                width=config.vision_width,
                obs_mode=config.vision_obs_mode,
                frame_stack=config.vision_frame_stack,
            )
            if config.vision_privileged_critic:
                if env_name != 'safe_pathway_walker2d':
                    raise ValueError(
                        '--vision_privileged_critic currently requires '
                        '--env_name safe_pathway_walker2d'
                    )
                if config.vision_obs_mode != 'pixels':
                    raise ValueError(
                        '--vision_privileged_critic requires '
                        '--vision_obs_mode pixels'
                    )
                vision_kwargs['privileged_obs_key'] = 'privileged_state'
            train_kwargs['vision'] = True
            train_kwargs['vision_kwargs'] = vision_kwargs
            if config.vision_privileged_critic:
                policy_obs_key = ''
                value_obs_key = 'privileged_state'
            else:
                state_obs_key = 'state' if config.vision_obs_mode == 'pixels+state' else ''
                policy_obs_key = state_obs_key
                value_obs_key = state_obs_key
            train_kwargs['network_factory'] = make_vision_network_factory(
                alg_name,
                policy_obs_key=policy_obs_key,
                value_obs_key=value_obs_key,
            )
            train_kwargs['augment_pixels'] = True

        # Environment-only kwargs are consumed by the curriculum stage
        # factory rather than forwarded to the P3O trainer.
        train_kwargs['env_kwargs'] = config.env_kwargs or {}

        environment_factory = None
        if config.vision:
            environment_factory, wrap_env_fn = make_mjwarp_curriculum_components(
                config.num_envs, config.num_eval_envs,
            )
            train_kwargs['wrap_env_fn'] = wrap_env_fn

        # Train with curriculum
        policy_fn, final_params, results, eval_env = curriculum.train_curriculum(
            stages=stages,
            train_fn=train_fn_base,
            train_kwargs=train_kwargs,
            progress_fn=progress_fn,
            seed=seed,
            environment_factory=environment_factory,
        )

        # Print final summary
        print("\n" + "=" * 60)
        print("CURRICULUM TRAINING SUMMARY")
        print("=" * 60)
        for result in results:
            print(f"\nStage {result.stage_idx + 1}: {result.env_name}")
            print(f"  Steps: {result.num_steps:,}")
            print(f"  Time: {result.training_time:.1f}s")
            if 'eval/episode_reward' in result.final_metrics:
                print(f"  Final reward: {result.final_metrics['eval/episode_reward']:.2f}")
            if 'eval/episode_cost' in result.final_metrics:
                print(f"  Final cost: {result.final_metrics['eval/episode_cost']:.2f}")

        if not config.skip_video:
            video_length = config.video_length if config.video_length else config.episode_length
            if video_length is None:
                video_length = getattr(eval_env, 'episode_length', None)
            record_episode_video(
                env=eval_env,
                make_inference_fn=policy_fn,
                params=final_params,
                steps=video_length,
                cameras=config.cameras,
                width=config.video_width,
                height=config.video_height,
                fps=config.video_fps,
                frame_stride=config.video_frame_stride,
                out_name=run_name,
                log_to_wandb=config.use_wandb,
                seed=seed,
                num_episodes=config.num_video_episodes,
            )

        # Finish wandb run if active
        if use_wandb and wandb.run is not None:
            wandb.finish()

    print("\nAll experiments completed!")


if __name__ == '__main__':
    main()
