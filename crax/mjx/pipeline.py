# Copyright 2024 The Brax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Physics pipeline for fully articulated dynamics and collisiion."""
# pylint:disable=g-multiple-import
# pylint:disable=g-importing-member
import inspect
from typing import Optional
import numpy as np

from crax.base import Contact, Motion, System, Transform
from crax.mjx.base import State
import jax
from jax import numpy as jp
from mujoco import mjx
from mujoco.mjx._src.types import Contact as MJXContact
from mujoco.mjx._src.types import Impl

_ZERO_ARRAYS_CACHE = {}


def _get_zero_array(shape, dtype):
  key = (tuple(shape), np.dtype(dtype))
  if key not in _ZERO_ARRAYS_CACHE:
    _ZERO_ARRAYS_CACHE[key] = np.zeros(shape, dtype)
  return _ZERO_ARRAYS_CACHE[key]


def _reformat_contact_warp(data) -> MJXContact:
  """Rebuild the structured contact pytree from DataWarp's flat fields."""
  impl = data._impl
  geom = impl.contact__geom
  naconmax = int(impl.naconmax)
  dim_shape = (naconmax,)
  efc_shape = (naconmax, 4)
  return MJXContact(
      dist=impl.contact__dist,
      pos=impl.contact__pos,
      frame=impl.contact__frame,
      includemargin=impl.contact__includemargin,
      friction=impl.contact__friction,
      solref=impl.contact__solref,
      solreffriction=impl.contact__solreffriction,
      solimp=impl.contact__solimp,
      dim=_get_zero_array(dim_shape, np.int32),
      geom1=geom[..., 0],
      geom2=geom[..., 1],
      geom=geom,
      efc_address=_get_zero_array(efc_shape, np.int32),
  )


def make_data_for(sys: System):
  """Create mjx.Data using the implementation stored on the System.
  """
  if 'impl' in inspect.signature(mjx.make_data).parameters:
    model_impl = getattr(sys, 'impl', None)
    if str(model_impl).endswith('.WARP'):
      if sys.mj_model is None:
        raise ValueError(
            'Warp System needs sys.mj_model (raw mujoco.MjModel) for '
            'mjx.make_data(impl="warp"); load via crax.io.mjcf with '
            'impl="warp".'
        )
      kwargs = {'impl': 'warp'}
      if sys.warp_naconmax is not None:
        kwargs['naconmax'] = sys.warp_naconmax
      return mjx.make_data(sys.mj_model, **kwargs)
  return mjx.make_data(sys)


def _reformat_contact(sys: System, data) -> Contact:
  """Convert a backend contact object to CRAX's contact pytree."""
  if _is_warp_data(data, sys):
    contact = _reformat_contact_warp(data)
  else:
    contact = data

  elasticity = jp.zeros(contact.pos.shape[0])
  body1 = jp.array(sys.geom_bodyid)[contact.geom1] - 1
  body2 = jp.array(sys.geom_bodyid)[contact.geom2] - 1
  link_idx = (body1, body2)
  return Contact(link_idx=link_idx, elasticity=elasticity, **contact.__dict__)


def _is_warp_data(data, sys: Optional[System] = None) -> bool:
  return (
      (sys is not None and getattr(sys, 'impl', None) == Impl.WARP)
      or getattr(data, 'impl', None) == Impl.WARP
      or type(getattr(data, '_impl', None)).__name__ == 'DataWarp'
  )


def _without_brax_contact(data):
  """Remove CRAX's contact leaf before a DataWarp step."""
  return data.replace(contact=None)


def _as_pipeline_state(data, q, qd, x, xd, contact):
  data_args = dict(data.__dict__)
  data_args.update(q=q, qd=qd, x=x, xd=xd, contact=contact)
  return State(**data_args)


def init(
    sys: System,
    q: jax.Array,
    qd: jax.Array,
    act: Optional[jax.Array] = None,
    ctrl: Optional[jax.Array] = None,
    unused_debug: bool = False,
) -> State:
  """Initializes physics data.

  Args:
    sys: a brax System
    q: (q_size,) joint angle vector
    qd: (qd_size,) joint velocity vector
    act: actuator activations
    ctrl: actuator controls
    unused_debug: ignored

  Returns:
    data: initial physics data
  """

  data = make_data_for(sys)
  data = data.replace(qpos=q, qvel=qd)
  if act is not None:
    data = data.replace(act=act)
  if ctrl is not None:
    data = data.replace(ctrl=ctrl)

  data = mjx.forward(sys, data)

  q, qd = data.qpos, data.qvel
  x = Transform(pos=data.xpos[1:], rot=data.xquat[1:])
  cvel = Motion(vel=data.cvel[1:, 3:], ang=data.cvel[1:, :3])
  offset = data.xpos[1:, :] - data.subtree_com[sys.body_rootid[1:]]
  offset = Transform.create(pos=offset)
  xd = offset.vmap().do(cvel)

  if _is_warp_data(data, sys):
    brax_contact = _reformat_contact(sys, data)
  else:
    mjx_contact = data._impl.contact if hasattr(data, '_impl') else data.contact
    brax_contact = _reformat_contact(sys, mjx_contact)
  return _as_pipeline_state(data, q, qd, x, xd, brax_contact)


def step(
    sys: System, state: State, act: jax.Array, unused_debug: bool = False
) -> State:
  """Performs a single physics step using position-based dynamics.

  Resolves actuator forces, joints, and forces at acceleration level, and
  resolves collisions at velocity level with baumgarte stabilization.

  Args:
    sys: a brax System
    state: physics data prior to step
    act: (act_size,) actuator input vector
    unused_debug: ignored

  Returns:
    x: updated link transform in world frame
    xd: updated link motion in world frame
  """
  data = state.replace(ctrl=act)
  is_warp = _is_warp_data(data, sys)
  if is_warp:
    data = _without_brax_contact(data)
  data = mjx.step(sys, data)

  q, qd = data.qpos, data.qvel
  x = Transform(pos=data.xpos[1:], rot=data.xquat[1:])
  cvel = Motion(vel=data.cvel[1:, 3:], ang=data.cvel[1:, :3])
  offset = data.xpos[1:, :] - data.subtree_com[sys.body_rootid[1:]]
  offset = Transform.create(pos=offset)
  xd = offset.vmap().do(cvel)

  if is_warp:
    contact = _reformat_contact(sys, data)
  elif (data._impl.ncon if hasattr(data, '_impl') else data.ncon) > 0:
    mjx_contact = data._impl.contact if hasattr(data, '_impl') else data.contact
    contact = _reformat_contact(sys, mjx_contact)
  else:
    contact = data._impl.contact if hasattr(data, '_impl') else data.contact

  return _as_pipeline_state(data, q, qd, x, xd, contact)
