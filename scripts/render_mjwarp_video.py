#!/usr/bin/env python3
"""Render first-person and optional side-view videos from an MJX-Warp checkpoint."""

import argparse
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
_xla = os.environ.get('XLA_FLAGS', '')
if '--xla_gpu_triton_gemm_any' not in _xla:
    os.environ['XLA_FLAGS'] = (_xla + ' --xla_gpu_triton_gemm_any=True').strip()

import imageio.v2 as iio  # noqa: E402
import jax  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from crax import envs  # noqa: E402
from crax.envs.wrappers import training  # noqa: E402
from crax.training.agents.ppo import checkpoint as ppo_checkpoint  # noqa: E402
from run_utils import make_vision_network_factory  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', required=True,
                    help='orbax step checkpoint dir (e.g. models/<run>/000000000016)')
    ap.add_argument('--outdir', default='videos')
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--fps', type=int, default=100)
    ap.add_argument('--nworld', type=int, default=128)
    ap.add_argument('--res', type=int, default=64)
    ap.add_argument(
        '--side_camera', default=None,
        help='optional MuJoCo camera for an external-view video '
             '(e.g. fixedfar); policy observations remain vision pixels',
    )
    ap.add_argument('--side_width', type=int, default=320)
    ap.add_argument('--side_height', type=int, default=240)
    ap.add_argument('--alg', default='ppo_cost',
                    help='algorithm used for training (affects network factory)')
    ap.add_argument('--obs_mode', default='pixels+state',
                    choices=['pixels', 'pixels+state'],
                    help='must match the checkpoint training obs_mode')
    ap.add_argument('--level', type=int, choices=[1, 2, 3], default=1,
                    help='Pathway difficulty level used by the checkpoint')
    ap.add_argument(
        '--privileged_critic', action='store_true',
        help='Use privileged_state for value/cost critics while keeping the '
             'policy input pixel-only',
    )
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    name = Path(args.checkpoint).name

    env = envs.get_environment(
        'safe_pathway_walker2d', level=args.level, vision=True,
        vision_kwargs={'nworld': args.nworld},
        warp_naconmax=max(48, 2 * args.nworld),
    )
    side_renderer = None
    side_data = None
    side_frames = []
    if args.side_camera is not None:
        side_renderer = mujoco.Renderer(
            env.sys.mj_model,
            height=args.side_height,
            width=args.side_width,
        )
        side_data = mujoco.MjData(env.sys.mj_model)
    from crax.envs.wrappers.pixel_observation_warp import (  # noqa: E402
        MjwarpPixelObservationWrapper,
    )
    env = MjwarpPixelObservationWrapper(
        training.wrap(env, episode_length=1000, action_repeat=1),
        camera='vision', height=args.res, width=args.res,
        obs_mode=args.obs_mode, frame_stack=1, nworld=args.nworld,
        privileged_obs_key=(
            'privileged_state' if args.privileged_critic else None
        ),
    )
    reset_fn = jax.jit(env.reset)
    step_wrapped = jax.jit(env.step)
    policy_fn = jax.jit(jax.vmap(
        ppo_checkpoint.load_policy(
            Path(args.checkpoint),
            network_factory=make_vision_network_factory(
                args.alg,
                policy_obs_key=('state' if args.obs_mode == 'pixels+state' else ''),
                value_obs_key=(
                    'privileged_state' if args.privileged_critic
                    else ('state' if args.obs_mode == 'pixels+state' else '')
                ),
            ),
            deterministic=False,
        )))
    state = reset_fn(jax.random.split(jax.random.PRNGKey(0), args.nworld))

    frames = []
    key = jax.random.PRNGKey(1)
    for t in range(args.steps):
        key, action_key = jax.random.split(key)
        action, _ = policy_fn(state.obs, jax.random.split(action_key, args.nworld))
        state = step_wrapped(state, action)
        frames.append(np.asarray(state.obs['pixels/vision'][0]))
        if side_renderer is not None:
            pipeline_state = state.pipeline_state
            side_data.qpos[:] = np.asarray(pipeline_state.qpos[0])
            side_data.qvel[:] = np.asarray(pipeline_state.qvel[0])
            if env.sys.mj_model.nmocap > 0:
                side_data.mocap_pos[:] = np.asarray(pipeline_state.mocap_pos[0])
                side_data.mocap_quat[:] = np.asarray(pipeline_state.mocap_quat[0])
            mujoco.mj_forward(env.sys.mj_model, side_data)
            side_renderer.update_scene(side_data, camera=args.side_camera)
            side_frames.append(side_renderer.render().copy())
        if bool(np.asarray(state.done[0])):
            break

    mp4 = outdir / f'first_person_{name}.mp4'
    iio.mimsave(mp4, frames, fps=args.fps)
    print(f'wrote {mp4} ({len(frames)} frames)')
    if side_renderer is not None:
        side_name = f'side_{args.side_camera}_{name}'
        side_mp4 = outdir / f'{side_name}.mp4'
        iio.mimsave(side_mp4, side_frames, fps=args.fps)
        side_renderer.close()
        print(f'wrote {side_mp4} ({len(side_frames)} frames)')


if __name__ == '__main__':
    main()
