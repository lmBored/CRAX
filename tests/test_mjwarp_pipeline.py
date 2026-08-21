"""Focused MJX-Warp batching regression tests."""

from crax import envs
from crax.mjx.pipeline import make_data_for
from crax.envs.wrappers import training
from crax.envs.wrappers.pixel_observation_warp import MjwarpPixelObservationWrapper
from crax.training import curriculum
from crax.training.agents.ppo import ppo_cost
from train_curriculum import build_mjwarp_vision_kwargs
import jax
import jax.numpy as jnp


def test_mjwarp_default_render_config_keeps_ffi_depth_workaround():
    """MuJoCo 3.10 needs a non-empty depth buffer under the JAX FFI path."""
    assert MjwarpPixelObservationWrapper.DEFAULT_RENDER_KWARGS['render_rgb'] is True
    assert MjwarpPixelObservationWrapper.DEFAULT_RENDER_KWARGS['render_depth'] is True


def test_mjwarp_default_camera_is_the_only_active_camera(monkeypatch):
    """The selected model camera maps to packed render-camera index zero."""
    raw = envs.get_environment(
        'safe_pathway_walker2d', level=1, vision=True,
        vision_kwargs={'nworld': 8}, warp_naconmax=16,
    )
    monkeypatch.setattr(
        MjwarpPixelObservationWrapper, '_create_context',
        lambda *args, **kwargs: None,
    )
    wrapped = MjwarpPixelObservationWrapper(
        training.wrap(raw, episode_length=1000, action_repeat=1),
        camera='vision', height=8, width=8, obs_mode='pixels+state',
        nworld=8,
    )

    assert wrapped._render_cam_id == 0
    assert wrapped._render_kwargs['cam_active'] == [True, False, False, False]


def test_autoreset_keeps_scalar_original_path_behavior():
    """A scalar, non-vmapped env still resets when its done flag is true."""
    raw = envs.get_environment('safe_pathway_walker2d', level=1, vision=False)
    wrapped = training.AutoResetWrapper(
        training.EpisodeWrapper(raw, episode_length=1, action_repeat=1)
    )
    state = wrapped.reset(jax.random.PRNGKey(4))
    reset_pipeline = state.pipeline_state

    next_state = wrapped.step(
        state, jnp.zeros((raw.action_size,), dtype=jnp.float32)
    )

    assert jnp.allclose(next_state.pipeline_state.qpos, reset_pipeline.qpos)


def test_warp_data_uses_configured_combined_contact_capacity():
    """The warp capacity is fixed when Data is created, before vmap."""
    env = envs.get_environment(
        'safe_pathway_walker2d',
        level=1,
        vision=True,
        vision_kwargs={'nworld': 1},
        warp_naconmax=16,
    )

    data = make_data_for(env.sys)

    assert env.sys.warp_naconmax == 16
    assert data._impl.naconmax == 16
    assert data._impl.contact__dist.shape == (16,)


def test_default_warp_contact_capacity_covers_eval_batch_headroom():
    """Default contact storage must exceed the observed 128-world peak."""
    assert envs.recommended_warp_naconmax(128) == 512
    assert envs.recommended_warp_naconmax(2048) == 8192


def test_warp_pipeline_survives_batched_reset_and_step():
    """CRAX's pipeline state remains valid through the MJX-Warp vmap rule."""
    raw = envs.get_environment(
        'safe_pathway_walker2d',
        level=1,
        vision=True,
        vision_kwargs={'nworld': 8},
        warp_naconmax=16,
    )
    wrapped = training.wrap(raw, episode_length=1000, action_repeat=1)
    reset = jax.jit(wrapped.reset)
    state = reset(jax.random.split(jax.random.PRNGKey(0), 8))
    step = jax.jit(wrapped.step)
    next_state = step(
        state,
        jnp.zeros((8, raw.action_size), dtype=jnp.float32),
    )

    assert next_state.pipeline_state.qpos.shape[0] == 8
    assert jnp.all(jnp.isfinite(next_state.pipeline_state.qpos))


def test_safe_pathway_exposes_lidar_without_changing_native_observation():
    """The critic input is copied from, not removed from, the base state obs."""
    raw = envs.get_environment('safe_pathway_walker2d', level=1, vision=False)
    state = raw.reset(jax.random.PRNGKey(9))

    privileged = state.info['privileged_state']
    assert privileged.shape == raw.privileged_state_size
    assert jnp.allclose(state.obs[-privileged.shape[-1]:], privileged)


def test_jax_pipeline_survives_contact_reformat():
    """The no-render baseline can step after contacts are populated."""
    raw = envs.get_environment(
        'safe_pathway_walker2d', level=1, vision=False,
    )
    wrapped = training.wrap(raw, episode_length=1000, action_repeat=1)
    state = jax.jit(wrapped.reset)(jax.random.split(jax.random.PRNGKey(3), 8))
    next_state = jax.jit(wrapped.step)(
        state,
        jnp.zeros((8, raw.action_size), dtype=jnp.float32),
    )

    assert jnp.all(jnp.isfinite(next_state.pipeline_state.qpos))
    assert hasattr(next_state.pipeline_state.contact, 'link_idx')


def test_mjwarp_wrapper_renders_a_batched_first_person_observation():
    """The wrapper emits non-empty RGB observations from a fixed context."""
    raw = envs.get_environment(
        'safe_pathway_walker2d',
        level=1,
        vision=True,
        vision_kwargs={'nworld': 8},
        warp_naconmax=16,
    )
    wrapped = MjwarpPixelObservationWrapper(
        training.wrap(raw, episode_length=1000, action_repeat=1),
        camera='vision',
        height=16,
        width=16,
        obs_mode='pixels+state',
        nworld=8,
        privileged_obs_key='privileged_state',
    )
    reset = jax.jit(wrapped.reset)
    state = reset(jax.random.split(jax.random.PRNGKey(1), 8))

    pixels = state.obs['pixels/vision']
    assert pixels.shape == (8, 16, 16, 3)
    assert pixels.dtype == jnp.uint8
    assert jnp.any(pixels != 0)
    assert state.obs['privileged_state'].shape == (8, 16)
    assert wrapped.observation_size['privileged_state'] == (16,)
    next_state = jax.jit(wrapped.step)(
        state, jnp.zeros((8, raw.action_size), dtype=jnp.float32)
    )
    assert next_state.obs['privileged_state'].shape == (8, 16)


def test_mjwarp_autoreset_preserves_reset_pipeline_state():
    """Warp's batched Data can be reset at an episode boundary."""
    nworld = 8
    raw = envs.get_environment(
        'safe_pathway_walker2d', level=1, vision=True,
        vision_kwargs={'nworld': nworld}, warp_naconmax=16,
    )
    wrapped = MjwarpPixelObservationWrapper(
        training.wrap(raw, episode_length=1, action_repeat=1),
        camera='vision', height=8, width=8, obs_mode='pixels+state',
        nworld=nworld,
    )
    reset = jax.jit(wrapped.reset)
    state = reset(jax.random.split(jax.random.PRNGKey(5), nworld))
    first_qpos = state.pipeline_state.qpos
    next_state = jax.jit(wrapped.step)(
        state, jnp.zeros((nworld, raw.action_size), dtype=jnp.float32)
    )

    assert jnp.allclose(next_state.pipeline_state.qpos, first_qpos)


def test_mjwarp_wrapper_preserves_inner_observation_for_action_repeat():
    """The inner training wrappers keep their native observation pytree."""
    nworld = 8
    raw = envs.get_environment(
        'safe_pathway_walker2d', level=1, vision=True,
        vision_kwargs={'nworld': nworld}, warp_naconmax=16,
    )
    wrapped = MjwarpPixelObservationWrapper(
        training.wrap(raw, episode_length=1000, action_repeat=2),
        camera='vision', height=8, width=8, obs_mode='pixels+state',
        nworld=nworld,
    )
    state = jax.jit(wrapped.reset)(jax.random.split(jax.random.PRNGKey(6), nworld))

    assert state.info['_mjwarp_original_obs'].shape == (nworld, 33)
    next_state = jax.jit(wrapped.step)(
        state, jnp.zeros((nworld, raw.action_size), dtype=jnp.float32)
    )
    assert next_state.obs['pixels/vision'].shape == (nworld, 8, 8, 3)


def test_mjwarp_wrapper_matches_ppo_outer_device_vmap():
    """The wrapper remains valid under PPO's outer device-axis vmap."""
    nworld = 8
    raw = envs.get_environment(
        'safe_pathway_walker2d',
        level=1,
        vision=True,
        vision_kwargs={'nworld': nworld},
        warp_naconmax=16,
    )
    wrapped = MjwarpPixelObservationWrapper(
        training.wrap(raw, episode_length=1000, action_repeat=1),
        camera='vision',
        height=16,
        width=16,
        obs_mode='pixels+state',
        nworld=nworld,
    )
    reset = jax.jit(jax.vmap(wrapped.reset))
    keys = jax.random.split(jax.random.PRNGKey(2), nworld).reshape(
        (1, nworld, 2)
    )
    state = reset(keys)
    assert state.obs['pixels/vision'].shape == (1, nworld, 16, 16, 3)

    step = jax.jit(jax.vmap(wrapped.step))
    action = jnp.zeros((1, nworld, raw.action_size), dtype=jnp.float32)
    next_state = step(state, action)
    assert next_state.obs['pixels/vision'].shape == (1, nworld, 16, 16, 3)
    assert jnp.all(jnp.isfinite(next_state.pipeline_state.qpos))


def test_ppo_cost_forwards_custom_environment_wrapper(monkeypatch):
    """PPO-Cost must preserve MJX-Warp's custom batch composition."""
    captured = {}

    def fake_train(**kwargs):
        captured.update(kwargs)
        return None, None, None, eval_environment

    monkeypatch.setattr(ppo_cost.ppo_train, 'train', fake_train)

    def custom_wrap(env, episode_length, action_repeat,
                    randomization_fn=None):
        return ('custom', env, episode_length, action_repeat, randomization_fn)

    environment = object()
    eval_environment = object()
    result = ppo_cost.train_ppo_cost(
        environment=environment,
        num_timesteps=0,
        wrap_env_fn=custom_wrap,
        eval_env=eval_environment,
        num_evals=5,
        num_eval_envs=4,
        deterministic_eval=True,
    )

    assert captured['environment'] is environment
    assert captured['wrap_env_fn'] is not None
    assert captured['num_evals'] == 5
    assert captured['num_eval_envs'] == 4
    assert captured['deterministic_eval'] is True
    wrapped = captured['wrap_env_fn'](
        environment, episode_length=100, action_repeat=1,
    )
    assert isinstance(wrapped, ppo_cost.RewardMinusCostWrapper)
    assert wrapped.env[0] == 'custom'
    assert result[3] is eval_environment


def test_training_cli_parses_false_boolean_values():
    """HPC flags such as --use_wandb False must actually disable them."""
    from configs.training_config import build_base_parser

    config = build_base_parser().parse_args([
        '--use_wandb', 'False', '--store_model', 'False',
    ])
    assert config.use_wandb is False
    assert config.store_model is False


def test_curriculum_factory_is_used_and_vision_kwargs_stay_out_of_trainer():
    """Curriculum vision stages must use per-stage render contexts."""
    factory_calls = []
    trainer_calls = []

    def environment_factory(env_name, level, env_creation_kwargs):
        factory_calls.append((env_name, level, env_creation_kwargs))
        return object(), object()

    def fake_train(
            environment, eval_env, num_timesteps, seed, progress_fn,
            pretrained_params=None, num_evals=0, episode_length=None,
            restore_checkpoint_path=None,
            **kwargs,
    ):
        assert kwargs == {}
        trainer_calls.append({
            'environment': environment,
            'eval_env': eval_env,
            'num_timesteps': num_timesteps,
            'seed': seed,
            'pretrained_params': pretrained_params,
        })
        return lambda params: None, f'params-{len(trainer_calls)}', {}, eval_env

    curriculum.train_curriculum(
        stages=curriculum.create_difficulty_curriculum(
            'safe_pathway_walker2d', [1, 2], 10,
        ),
        train_fn=fake_train,
        train_kwargs={
            'vision': True,
            'vision_kwargs': {'obs_mode': 'pixels'},
            'num_evals': 0,
        },
        environment_factory=environment_factory,
        seed=7,
    )

    assert [(name, level) for name, level, _ in factory_calls] == [
        ('safe_pathway_walker2d', 1),
        ('safe_pathway_walker2d', 2),
    ]
    assert all(call['num_timesteps'] == 10 for call in trainer_calls)
    assert trainer_calls[0]['pretrained_params'] is None
    assert trainer_calls[1]['pretrained_params'] == 'params-1'
    assert all('vision' not in call and 'vision_kwargs' not in call
               for call in trainer_calls)


def test_curriculum_vision_kwargs_use_separate_train_and_eval_world_counts():
    train_kwargs, eval_kwargs = build_mjwarp_vision_kwargs(
        camera='vision', height=64, width=64, frame_stack=1,
        privileged_critic=True, num_envs=2048, num_eval_envs=128,
    )

    assert train_kwargs['camera'] == 'vision'
    assert train_kwargs['nworld'] == 2048
    assert eval_kwargs['nworld'] == 128
    assert train_kwargs['privileged_obs_key'] == 'privileged_state'
    assert eval_kwargs['privileged_obs_key'] == 'privileged_state'


def test_vision_factory_accepts_json_checkpoint_shapes():
    """Orbax JSON list shapes must be accepted when rebuilding a policy."""
    from run_utils import make_vision_network_factory

    factory = make_vision_network_factory(
        'ppo_cost', policy_obs_key='state', value_obs_key='state'
    )
    networks = factory(
        {'pixels/vision': [16, 16, 3], 'state': [33]}, action_size=6
    )
    assert networks.policy_network is not None
