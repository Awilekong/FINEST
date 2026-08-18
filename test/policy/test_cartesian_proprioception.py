from __future__ import annotations

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from policy.proprioception import tcp_pose_9d
from policy.RDP.conversion import quaternion_wxyz_to_pose_9d


def test_tcp_pose_encoding_matches_rdp_protocol() -> None:
    position = np.asarray(
        [[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]], dtype=np.float32
    )
    quaternion = np.asarray(
        [[1.0, 0.0, 0.0, 0.0], [0.5, -0.5, 0.5, -0.5]],
        dtype=np.float32,
    )
    expected = quaternion_wxyz_to_pose_9d(position, quaternion)
    actual = tcp_pose_9d(position, quaternion)
    np.testing.assert_allclose(actual, expected, atol=1.0e-6)
    assert actual.dtype == np.float32


def test_tcp_pose_encoding_rejects_zero_quaternion() -> None:
    with pytest.raises(ValueError, match="zero-norm"):
        tcp_pose_9d(np.zeros(3), np.zeros(4))
