"""Render and upload two-view videos for a completed policy run."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping


def expected_video_paths(
        output_dir: Path,
        checkpoint_name: str,
        side_camera: str,
) -> dict[str, Path]:
    """Return the stable egocentric and side-view output paths."""
    return {
        'egocentric': output_dir / f'first_person_{checkpoint_name}.mp4',
        'side': output_dir / f'side_{side_camera}_{checkpoint_name}.mp4',
    }


def video_log_keys() -> dict[str, str]:
    """Return stable W&B keys for the two rendered views."""
    return {
        'egocentric': 'video/egocentric',
        'side': 'video/side',
    }


def resolve_upload_step(
        requested_step: int | None,
        current_step: int | None,
) -> int | None:
    """Keep an explicit resumed-run upload step monotonic for W&B."""
    if requested_step is None or current_step is None:
        return requested_step
    return max(requested_step, current_step + 1)


def current_wandb_step(run: object) -> int | None:
    """Read the SDK's resumed local step, not ``Run.step`` (which is zero)."""
    for attribute in ('_local_step', 'starting_step', 'step'):
        value = getattr(run, attribute, None)
        if value is not None:
            return int(value)
    return None


def build_render_command(
        checkpoint: Path,
        output_dir: Path,
        level: int,
        algorithm: str,
        steps: int,
        fps: int,
        resolution: int,
        side_camera: str,
        privileged_critic: bool,
        python_bin: str = sys.executable,
) -> list[str]:
    """Build the renderer command used by local and Slurm uploaders."""
    command = [
        python_bin,
        'scripts/render_mjwarp_video.py',
        '--checkpoint', str(checkpoint),
        '--outdir', str(output_dir),
        '--steps', str(steps),
        '--fps', str(fps),
        '--nworld', '1',
        '--res', str(resolution),
        '--alg', algorithm,
        '--obs_mode', 'pixels',
        '--level', str(level),
        '--side_camera', side_camera,
    ]
    if privileged_critic:
        command.append('--privileged_critic')
    return command


def _upload_to_wandb(
        paths: Mapping[str, Path],
        project: str,
        run_id: str,
        step: int | None,
        fps: int,
) -> None:
    import wandb

    run = wandb.init(
        project=project,
        id=run_id,
        resume='must',
        job_type='video',
    )
    try:
        keys = video_log_keys()
        payload = {
            keys['egocentric']: wandb.Video(
                str(paths['egocentric']), fps=fps, format='mp4',
            ),
            keys['side']: wandb.Video(
                str(paths['side']), fps=fps, format='mp4',
            ),
        }
        current_step = current_wandb_step(run)
        log_step = resolve_upload_step(step, current_step)
        if log_step is None:
            wandb.log(payload)
        else:
            wandb.log(payload, step=log_step)
    finally:
        run.finish()


def render_and_upload(
        checkpoint: Path,
        output_dir: Path,
        level: int,
        algorithm: str,
        steps: int,
        fps: int,
        resolution: int,
        side_camera: str,
        privileged_critic: bool,
        project: str,
        run_id: str,
        step: int | None = None,
) -> dict[str, Path]:
    """Render both views, validate their files, and append them to W&B."""
    output_dir.mkdir(parents=True, exist_ok=True)
    command = build_render_command(
        checkpoint=checkpoint,
        output_dir=output_dir,
        level=level,
        algorithm=algorithm,
        steps=steps,
        fps=fps,
        resolution=resolution,
        side_camera=side_camera,
        privileged_critic=privileged_critic,
    )
    subprocess.run(command, check=True)

    paths = expected_video_paths(output_dir, checkpoint.name, side_camera)
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            'Renderer did not create both required videos: '
            + ', '.join(missing)
        )
    _upload_to_wandb(
        paths, project=project, run_id=run_id, step=step, fps=fps,
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--level', type=int, choices=[1, 2, 3], required=True)
    parser.add_argument('--algorithm', '--alg', dest='algorithm', default='p3o')
    parser.add_argument('--privileged_critic', action='store_true')
    parser.add_argument('--side_camera', default='fixedfar')
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--resolution', type=int, default=64)
    parser.add_argument('--project', default='crax-p3o-pathway')
    parser.add_argument('--run_id', required=True)
    parser.add_argument('--step', type=int, default=None)
    args = parser.parse_args()

    if os.environ.get('WANDB_MODE', 'online') != 'online':
        raise SystemExit('WANDB_MODE must be online for video upload')
    paths = render_and_upload(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        level=args.level,
        algorithm=args.algorithm,
        steps=args.steps,
        fps=args.fps,
        resolution=args.resolution,
        side_camera=args.side_camera,
        privileged_critic=args.privileged_critic,
        project=args.project,
        run_id=args.run_id,
        step=args.step,
    )
    for view, path in paths.items():
        print(f'{view}: {path}')


if __name__ == '__main__':
    main()
