from pathlib import Path
from types import SimpleNamespace

from scripts.upload_policy_videos import (
    build_render_command,
    current_wandb_step,
    expected_video_paths,
    resolve_upload_step,
    video_log_keys,
)


def test_render_command_requests_egocentric_and_fixed_side_views():
    command = build_render_command(
        checkpoint=Path('/models/run/000500170752'),
        output_dir=Path('/videos/run'),
        level=3,
        algorithm='p3o',
        steps=500,
        fps=30,
        resolution=64,
        side_camera='fixedfar',
        privileged_critic=False,
    )

    assert '--side_camera' in command
    assert command[command.index('--side_camera') + 1] == 'fixedfar'
    assert command[command.index('--level') + 1] == '3'
    assert command[command.index('--obs_mode') + 1] == 'pixels'


def test_privileged_render_command_selects_privileged_value_critic():
    command = build_render_command(
        checkpoint=Path('/models/run/000500170752'),
        output_dir=Path('/videos/run'),
        level=3,
        algorithm='p3o',
        steps=500,
        fps=30,
        resolution=64,
        side_camera='fixedfar',
        privileged_critic=True,
    )

    assert '--privileged_critic' in command


def test_video_upload_uses_stable_two_view_wandb_keys():
    paths = expected_video_paths(Path('/videos/run'), '000500170752', 'fixedfar')

    assert paths['egocentric'].name == 'first_person_000500170752.mp4'
    assert paths['side'].name == 'side_fixedfar_000500170752.mp4'
    assert video_log_keys() == {
        'egocentric': 'video/egocentric',
        'side': 'video/side',
    }


def test_upload_step_is_monotonic_when_resumed_run_is_ahead():
    assert resolve_upload_step(500170752, 500170753) == 500170754
    assert resolve_upload_step(None, 500170753) is None


def test_current_wandb_step_uses_resumed_local_step_not_public_step():
    run = SimpleNamespace(step=0, _local_step=500170753)

    assert current_wandb_step(run) == 500170753
