"""Tests for the MJX-Warp-only vision wiring."""

from pathlib import Path

from configs.training_config import build_base_parser


ROOT = Path(__file__).parents[1]


def test_vision_has_no_renderer_selector():
    """Vision configuration should select the sole supported renderer."""
    config = build_base_parser().parse_args([])

    assert not hasattr(config, 'vision_render_backend')
    assert not hasattr(config, 'vision_render_' + 'nworld')


def test_legacy_gpu_backend_is_removed_from_production_wiring():
    """No production Python/configuration file should reference the old backend."""
    production_files = [
        *ROOT.joinpath('crax').rglob('*.py'),
        *ROOT.joinpath('configs').rglob('*.py'),
        ROOT / 'run_utils.py',
        ROOT / 'train_env.py',
        ROOT / 'train_curriculum.py',
        ROOT / 'train_transfer.py',
        *ROOT.joinpath('scripts').rglob('*.py'),
    ]
    legacy_name = 'pixel' + 'brax'
    matches = {
        str(path.relative_to(ROOT))
        for path in production_files
        if legacy_name in path.read_text()
    }

    assert matches == set()


def test_legacy_gpu_wrapper_file_is_removed():
    """The old GPU wrapper must not remain importable."""
    legacy_wrapper = ROOT / 'crax' / 'envs' / 'wrappers' / (
        'pixel_observation_' + 'gpu.py'
    )
    assert not legacy_wrapper.exists()
