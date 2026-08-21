"""Tests for asymmetric vision actor/critic observation routing."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp

from crax.training.agents.ppo.networks_vision import make_ppo_networks_vision


def test_privileged_state_is_used_by_value_but_not_policy_network():
    networks = make_ppo_networks_vision(
        observation_size={
            'pixels/vision': (64, 64, 3),
            'privileged_state': (16,),
        },
        action_size=6,
        policy_hidden_layer_sizes=(32,),
        value_hidden_layer_sizes=(32,),
        policy_obs_key='',
        value_obs_key='privileged_state',
    )

    policy_params = networks.policy_network.init(jax.random.PRNGKey(0))
    value_params = networks.value_network.init(jax.random.PRNGKey(1))

    # VisionMLP emits 64 pooled CNN features. Only the value MLP should have
    # an additional 16-dimensional privileged input.
    assert policy_params['params']['MLP_0']['hidden_0']['kernel'].shape == (64, 32)
    assert value_params['params']['MLP_0']['hidden_0']['kernel'].shape == (80, 32)

    obs = {
        'pixels/vision': jnp.zeros((1, 64, 64, 3), dtype=jnp.uint8),
        'privileged_state': jnp.zeros((1, 16), dtype=jnp.float32),
    }
    normalizer = SimpleNamespace(
        count=jnp.array(1.0),
        mean={'privileged_state': jnp.zeros(16)},
        summed_variance={'privileged_state': jnp.ones(16)},
        std={'privileged_state': jnp.ones(16)},
    )
    policy_logits = networks.policy_network.apply(None, policy_params, obs)
    value = networks.value_network.apply(normalizer, value_params, obs)

    assert policy_logits.shape == (1, 12)
    assert value.shape == (1,)
