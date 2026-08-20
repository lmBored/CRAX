"""
Training script for Safe-Brax experiments with configs.
Based on mourad_lag.ipynb training approach.
"""

import functools
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import wandb
from crax import envs
from configs.training_config import build_base_parser
from run_utils import (
    collect_rollout_metrics, record_episode_video, setup_gpu_environment,
    get_algorithm_train_fn, filter_kwargs_for_fn, custom_progress_fn,
    make_vision_network_factory,
)


def _find_latest_checkpoint(model_dir: str) -> str:
    """Return the most recently modified Orbax checkpoint directory."""
    root = Path(__file__).parent.resolve() / model_dir
    if not root.exists():
        raise ValueError(
            f"--resume_latest: {root} does not exist. "
            "Run training with --store_model first."
        )
    candidates = []
    for run_dir in root.iterdir():
        if not run_dir.is_dir() or run_dir.name.startswith('.'):
            continue
        candidates.extend(
            p for p in run_dir.iterdir()
            if p.is_dir()
            and p.name.isdigit()
            and (p / 'ppo_network_config.json').exists()
        )
    if not candidates:
        raise ValueError(
            f"--resume_latest: no checkpoints under {root}. "
            "Run training with --store_model first."
        )
    return str(max(candidates, key=lambda p: p.stat().st_mtime))


def main():
    """Main function to run training from command line."""
    parser = build_base_parser(description='Train Safe-Brax agents from config files')
    config = parser.parse_args()

    env_name = config.env_name
    alg_name = config.alg
    difficulty = config.difficulty
    use_wandb = config.use_wandb

    # Setup GPU environment
    setup_gpu_environment()

    # Run training for each seed
    for seed in config.seeds:
        print(f"\n{'=' * 50}")
        print(f"Running experiment with seed {seed}")
        print(f"{'=' * 50}\n")

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        run_name = f"{env_name}_Level_{difficulty}_{alg_name}_seed{seed}_{timestamp}"

        # Build vision kwargs if vision mode is enabled
        vision_kwargs = None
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
            print(
                "Vision mode: MJX-Warp rendering, "
                f"camera='{config.vision_camera}', "
                f"{config.vision_width}x{config.vision_height}"
            )

        # MJX-Warp bakes a fixed world count into each render context, so the
        # training and evaluation envs need their own nworld.
        train_vk = eval_vk = vision_kwargs
        if vision_kwargs is not None:
            train_vk = dict(vision_kwargs)
            eval_vk = dict(vision_kwargs)
            train_vk['nworld'] = config.num_envs
            eval_vk['nworld'] = config.num_eval_envs

        # Create environments with difficulty level
        env_kwargs = config.env_kwargs or {}
        if env_name == 'safe_velocity':
            env_kwargs['agent'] = config.agent
        env = envs.get_environment(
            env_name, level=difficulty, vision=config.vision,
            vision_kwargs=train_vk,
            **env_kwargs,
        )
        eval_env = envs.get_environment(
            env_name, level=difficulty, vision=config.vision,
            vision_kwargs=eval_vk,
            **env_kwargs,
        )

        # Determine the episode length
        episode_length = config.episode_length or env_kwargs.get('episode_length') or getattr(env, 'episode_length', None)

        print(f"Training environment '{env_name}' instantiated with difficulty {difficulty}.")
        print(f"Evaluation environment '{env_name}' instantiated with difficulty {difficulty}.")

        cli_cfg = vars(config)
        runtime_cfg = {"seed": seed, "timestamp": timestamp, "episode_length": episode_length}
        cfg = {**cli_cfg, **runtime_cfg}

        if use_wandb:
            # Prepare wandb config
            wandb_config = cfg.copy()
            wandb_project = config.wandb_project
            wandb_group = config.wandb_group if config.wandb_group else env_name
            wandb_tags = config.wandb_tags

            # Initialize wandb
            wandb.init(
                project=wandb_project,
                name=run_name,
                id=run_name,
                config=wandb_config,
                group=wandb_group,
                job_type=alg_name,
                tags=wandb_tags,
            )

        if config.store_model:
            root_dir = Path(__file__).parent.resolve()
            ckpt_root = root_dir / config.model_dir / run_name
            os.makedirs(ckpt_root, exist_ok=True)
            cfg["save_checkpoint_path"] = ckpt_root
        else:
            ckpt_root = None

        if config.resume_latest:
            cfg["restore_checkpoint_path"] = _find_latest_checkpoint(
                config.model_dir
            )
            print(
                f"Warm-starting from latest checkpoint: "
                f"{cfg['restore_checkpoint_path']}"
            )

        # Setup metrics collection
        progress_fn = functools.partial(custom_progress_fn, use_wandb=use_wandb, verbose=not config.quiet)

        # Get the appropriate training function
        train_fn_base = get_algorithm_train_fn(alg_name)
        train_kwargs = filter_kwargs_for_fn(train_fn_base, cfg)

        # Inject vision network factory if vision mode is enabled
        if config.vision:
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
            from crax.envs.wrappers.pixel_observation_warp import (
                MjwarpPixelObservationWrapper,
            )

            _eval_env_ref = eval_env

            def _mjwarp_wrap_env(env, episode_length, action_repeat,
                                 randomization_fn=None):
                vk = eval_vk if env is _eval_env_ref else train_vk
                wrapped = envs.training.wrap(
                    env, episode_length=episode_length,
                    action_repeat=action_repeat,
                    randomization_fn=randomization_fn,
                )
                return MjwarpPixelObservationWrapper(wrapped, **vk)

            train_kwargs['wrap_env_fn'] = _mjwarp_wrap_env

        train_fn = functools.partial(train_fn_base, **train_kwargs)

        sys.stdout.flush()
        make_inference_fn, params, final_metrics, eval_env = train_fn(
            environment=env,
            eval_env=eval_env,
            progress_fn=progress_fn
        )
        print("Training finished.")

        # Log final metrics to wandb
        if use_wandb and wandb.run is not None and final_metrics:
            final_log_data = {}
            for key, value in final_metrics.items():
                if value is not None:
                    if isinstance(value, (np.ndarray,)) and value.ndim > 0:
                        value = value.mean()
                    final_log_data[key] = value
            if final_log_data:
                wandb.log(final_log_data, step=int(config.num_timesteps))

        if not config.skip_rollout:
            print(f"\nPerforming rollout evaluation...")
            rollout_metrics = collect_rollout_metrics(
                env_name=env_name,
                make_inference_fn=make_inference_fn,
                params=params,
                num_steps=config.rollout_steps,
                seed=seed,
                save_trajectory=True,
                save_plots=True,
                level=config.difficulty,
                env_kwargs=config.env_kwargs,
            )

        if not config.skip_video:
            video_length = config.video_length if config.video_length else config.episode_length
            if video_length is None:
                video_length = getattr(eval_env, 'episode_length', None) or getattr(eval_env, 'default_episode_length', None)
            if config.vision:
                checkpoints = [] if ckpt_root is None else [
                    p for p in ckpt_root.iterdir()
                    if p.is_dir() and p.name.isdigit()
                    and (p / 'ppo_network_config.json').exists()
                ]
                if not checkpoints:
                    print(
                        'Skipping MJX-Warp video: no saved checkpoint is '
                        'available; use scripts/render_mjwarp_video.py after '
                        'saving a model.'
                    )
                else:
                    checkpoint = max(
                        checkpoints, key=lambda p: p.stat().st_mtime
                    )
                    render_cmd = [
                        sys.executable, 'scripts/render_mjwarp_video.py',
                        '--checkpoint', str(checkpoint),
                        '--outdir', 'videos',
                        '--steps', str(video_length),
                        '--fps', str(config.video_fps),
                        '--nworld', str(eval_vk['nworld']),
                        '--res', str(config.vision_height),
                        '--alg', alg_name,
                        '--obs_mode', config.vision_obs_mode,
                    ]
                    print(f'Launching MJX-Warp video: {" ".join(render_cmd)}')
                    subprocess.run(render_cmd, check=True)
                    first_person_video = (
                        Path('videos') / f'first_person_{checkpoint.name}.mp4'
                    )
                    if (
                        use_wandb and wandb.run is not None
                        and first_person_video.exists()
                    ):
                        wandb.log({
                            'video/first_person': wandb.Video(
                                str(first_person_video),
                                fps=config.video_fps,
                                format='mp4',
                            )
                        })
            else:
                video_env = envs.get_environment(
                    env_name, level=difficulty, **env_kwargs,
                )
                video_inference_fn = make_inference_fn
                record_episode_video(
                    env=video_env,
                    make_inference_fn=video_inference_fn,
                    params=params,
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
        if config.use_wandb and wandb.run is not None:
            wandb.finish()

    print("\nAll experiments completed!")


if __name__ == "__main__":
    main()
