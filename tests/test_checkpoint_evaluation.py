import numpy as np

from scripts.evaluate_checkpoint import (
    build_observation_keys,
    default_eval_seeds,
    json_safe,
)


def test_default_eval_seeds_are_five_independent_seeds():
    assert default_eval_seeds() == [0, 1, 2, 3, 4]


def test_privileged_critic_routing_keeps_pixels_only_policy():
    assert build_observation_keys(privileged_critic=False) == ('', '')
    assert build_observation_keys(privileged_critic=True) == (
        '', 'privileged_state'
    )


def test_json_safe_converts_numpy_scalars_and_arrays():
    value = {
        'scalar': np.float32(1.25),
        'array': np.asarray([1, 2], dtype=np.int32),
    }

    assert json_safe(value) == {'scalar': 1.25, 'array': [1, 2]}
