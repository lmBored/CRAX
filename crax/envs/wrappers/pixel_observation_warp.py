"""MJX-Warp GPU-batched pixel observations.

Apply this wrapper after the training batch wrapper so one FFI render call
handles all worlds. It exposes ``pixels/<camera>`` observations as uint8 RGB.
"""

from typing import Dict, Mapping, Optional, Tuple

import jax
import jax.numpy as jnp
import mujoco

from crax.envs.base import Env, State, Wrapper

try:
    import warp  # noqa: F401  (import check only)
    from mujoco import mjx as _mjx
    _WARP_AVAILABLE = True
except ImportError:
    _mjx = None
    _WARP_AVAILABLE = False


class MjwarpPixelObservationWrapper(Wrapper):
    """Adds MJX-Warp batched pixel observations to a wrapped CRAX env.

    Args:
        env: the (already Vmap-wrapped) environment.
        camera: name of the MuJoCo camera to render from (must exist in XML).
        height: render height in pixels.
        width: render width in pixels.
        obs_mode: 'pixels', 'pixels+state', or 'state'.
        frame_stack: number of frames to stack channel-wise.
        nworld: fixed world count baked into the render context. Must equal
            the env batch size (e.g. 2048), or rendering will raise.
        privileged_obs_key: optional key in ``state.info`` to expose as an
            additional non-pixel observation.
        render_kwargs: overrides for the offscreen render-context kwargs:
            cam_res=(w, h), render_rgb, render_depth, use_textures,
            use_shadows, enable_specular, enabled_geom_groups.  Defaults match
            the MJX-Warp 3.10 API.
    """

    DEFAULT_RENDER_KWARGS: Dict[str, object] = {
        'render_rgb': True,
        # MuJoCo 3.10's vmapped FFI path needs a non-empty depth buffer.
        'render_depth': True,
        'use_textures': False,
        'use_shadows': False,
        'enable_specular': False,
        'enabled_geom_groups': [0, 1, 2],
    }

    def __init__(
        self,
        env: Env,
        camera: str = 'vision',
        height: int = 64,
        width: int = 64,
        obs_mode: str = 'pixels',
        frame_stack: int = 1,
        nworld: int = 2048,
        render_kwargs: Optional[Mapping[str, object]] = None,
        privileged_obs_key: Optional[str] = None,
    ):
        super().__init__(env)

        if not _WARP_AVAILABLE:
            raise ImportError(
                'MJX-Warp rendering requires mujoco-mjx>=3.10 with warp-lang '
                '(pip install -e "mujoco-mjx[warp]").'
            )
        if obs_mode not in ('pixels', 'pixels+state', 'state'):
            raise ValueError(
                f"obs_mode must be 'pixels', 'pixels+state', or 'state', got "
                f"'{obs_mode}'"
            )

        self._obs_key = f'pixels/{camera}'
        self._height = height
        self._width = width
        self._obs_mode = obs_mode
        self._frame_stack = max(1, frame_stack)
        self._channels = 3
        self._privileged_obs_key = privileged_obs_key
        self._privileged_state_size = None
        if privileged_obs_key is not None:
            self._privileged_state_size = getattr(
                self.env, 'privileged_state_size', None
            )
            if self._privileged_state_size is None:
                raise ValueError(
                    f"Environment does not expose a privileged observation "
                    f"size for key '{privileged_obs_key}'"
                )
        self._render_kwargs = dict(self.DEFAULT_RENDER_KWARGS)
        if render_kwargs:
            self._render_kwargs.update(render_kwargs)

        mj_model = self.sys.mj_model
        if mj_model is None:
            raise ValueError(
                'MJX-Warp wrapper needs env.sys.mj_model (load the system via '
                'crax.io.mjcf with impl="warp").'
            )

        cam_id = mujoco.mj_name2id(
            mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera
        )
        if cam_id == -1:
            available = [mj_model.camera(i).name for i in range(mj_model.ncam)]
            raise ValueError(
                f"Camera '{camera}' not found in model. Available: {available}"
            )
        self._cam_id = cam_id
        # MJX-Warp packs active cameras densely.
        self._render_kwargs.setdefault(
            'cam_active', [i == cam_id for i in range(mj_model.ncam)]
        )
        active_cameras = self._render_kwargs['cam_active']
        if len(active_cameras) != mj_model.ncam:
            raise ValueError(
                f"cam_active must have length {mj_model.ncam}, got "
                f"{len(active_cameras)}"
            )
        active_indices = [
            i for i, active in enumerate(active_cameras) if bool(active)
        ]
        if cam_id not in active_indices:
            raise ValueError(
                f"Camera '{camera}' is disabled by cam_active"
            )
        self._render_cam_id = active_indices.index(cam_id)

        self._ctx = self._create_context(
            mj_model, nworld, height, width, self._render_kwargs
        )

    def _create_context(self, mj_model, nworld, height, width, render_kwargs):
        return _mjx.create_render_context(
            mj_model,
            **dict(render_kwargs, nworld=nworld, cam_res=(width, height)),
        )

    def _render_pixels(self, pipeline_state):
        """Render the complete batch with one MJX-Warp FFI call."""
        from mujoco.mjx._src import render_util

        ctx_pytree = self._ctx.pytree()
        # CRAX's contact leaf would otherwise be traversed by the Warp marshal.
        st = pipeline_state.replace(contact=None)
        st = _mjx.refit_bvh(self.sys, st, ctx_pytree)
        rgb, _ = _mjx.render(self.sys, st, ctx_pytree)
        pixels = render_util.get_rgb(ctx_pytree, self._render_cam_id, rgb)
        return (pixels * 255.0).astype(jnp.uint8)

    def _build_obs(self, state_obs, pixels, info):
        if self._obs_mode == 'state':
            return state_obs
        privileged = None
        if self._privileged_obs_key is not None:
            if self._privileged_obs_key not in info:
                raise KeyError(
                    f"Environment state.info is missing privileged observation "
                    f"'{self._privileged_obs_key}'"
                )
            privileged = info[self._privileged_obs_key]
        if self._obs_mode == 'pixels':
            obs = {self._obs_key: pixels}
            if privileged is not None:
                obs[self._privileged_obs_key] = privileged
            return obs
        obs: Dict[str, jnp.ndarray] = {self._obs_key: pixels}
        if isinstance(state_obs, Mapping):
            obs['state'] = state_obs.get('state', state_obs)
        else:
            obs['state'] = state_obs
        if privileged is not None:
            obs[self._privileged_obs_key] = privileged
        return obs

    def _init_frame_buffer(self, pixels):
        if self._frame_stack <= 1:
            return pixels
        return jnp.concatenate([pixels] * self._frame_stack, axis=-1)

    def _update_frame_buffer(self, new_pixels, prev_stacked):
        if self._frame_stack <= 1:
            return new_pixels
        return jnp.concatenate(
            [prev_stacked[..., self._channels:], new_pixels], axis=-1
        )

    def reset(self, rng: jax.Array) -> State:
        state = self.env.reset(rng)
        if self._obs_mode == 'state':
            return state
        # Inner training wrappers consume the native observation on the next
        # step; expose pixels only at the outer wrapper boundary.
        state.info['_mjwarp_original_obs'] = state.obs
        pixels = self._render_pixels(state.pipeline_state)
        if self._frame_stack > 1:
            stacked = self._init_frame_buffer(pixels)
            state.info['_mjwarp_pixel_buffer'] = stacked
            pixels_out = stacked
        else:
            pixels_out = pixels
        return state.replace(
            obs=self._build_obs(state.obs, pixels_out, state.info)
        )

    def step(self, state: State, action: jax.Array) -> State:
        if self._obs_mode != 'state':
            original_obs = state.info['_mjwarp_original_obs']
            state = state.replace(obs=original_obs)
        state = self.env.step(state, action)
        if self._obs_mode == 'state':
            return state
        state.info['_mjwarp_original_obs'] = state.obs
        pixels = self._render_pixels(state.pipeline_state)
        if self._frame_stack > 1:
            prev = state.info['_mjwarp_pixel_buffer']
            stacked = self._update_frame_buffer(pixels, prev)
            state.info['_mjwarp_pixel_buffer'] = stacked
            pixels_out = stacked
        else:
            pixels_out = pixels
        return state.replace(
            obs=self._build_obs(state.obs, pixels_out, state.info)
        )

    @property
    def observation_size(self):
        if self._obs_mode == 'state':
            return self.env.observation_size
        stacked_channels = self._channels * self._frame_stack
        obs_size: Dict[str, Tuple[int, ...]] = {
            self._obs_key: (self._height, self._width, stacked_channels),
        }
        if self._obs_mode == 'pixels+state':
            inner_size = self.env.observation_size
            if isinstance(inner_size, int):
                obs_size['state'] = (inner_size,)
            elif isinstance(inner_size, Mapping):
                obs_size['state'] = inner_size.get('state', inner_size)
            else:
                obs_size['state'] = (inner_size,)
        if self._privileged_obs_key is not None:
            obs_size[self._privileged_obs_key] = tuple(
                self._privileged_state_size
            )
        return obs_size
