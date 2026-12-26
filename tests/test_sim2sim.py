from pathlib import Path

import mujoco
import numpy as np
import pytest

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.scripts.sim2sim import set_torque_limits


@pytest.mark.parametrize("model_name", ["XBot-L.xml", "XBot-L-terrain.xml"])
def test_actuator_torque_limits(model_name):
    root = Path(LEGGED_GYM_ROOT_DIR) / "resources/robots/XBot"
    model = mujoco.MjModel.from_xml_path(str(root / "mjcf" / model_name))
    limits = set_torque_limits(model, root / "urdf/XBot-L.urdf", 0.85)
    data = mujoco.MjData(model)
    expected = np.array([85, 85, 212.5, 212.5, 85, 85] * 2)
    np.testing.assert_allclose(limits, expected)
    for sign in (-1, 1):
        data.ctrl[:] = sign * 500
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.actuator_force, sign * expected)
