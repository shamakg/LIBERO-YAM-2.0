"""Rigid-body transform utilities — pure numpy port of the subset of
`robosuite.utils.transform_utils` that LIBERO-YAM's object-state code uses.

Quaternion convention: (x, y, z, w). Matches robosuite (and therefore LIBERO-PRO)
so ported BDDL task code remains numerically equivalent.
"""
from __future__ import annotations

import math

import numpy as np

_EPS = np.finfo(float).eps * 4.0


# ----------------------------------------------------------------------
# Quaternion ops
# ----------------------------------------------------------------------
def quat_multiply(q1, q0):
    """Hamilton product of two (x, y, z, w) quaternions."""
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q1
    return np.array(
        [
            x1 * w0 + y1 * z0 - z1 * y0 + w1 * x0,
            -x1 * z0 + y1 * w0 + z1 * x0 + w1 * y0,
            x1 * y0 - y1 * x0 + z1 * w0 + w1 * z0,
            -x1 * x0 - y1 * y0 - z1 * z0 + w1 * w0,
        ],
        dtype=np.float64,
    )


def quat_conjugate(q):
    x, y, z, w = q
    return np.array([-x, -y, -z, w], dtype=np.float64)


def quat_inverse(q):
    q = np.asarray(q, dtype=np.float64)
    return quat_conjugate(q) / np.dot(q, q)


def quat_norm(q):
    return float(np.linalg.norm(q))


def quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < _EPS:
        return np.array([0, 0, 0, 1], dtype=np.float64)
    return q / n


# ----------------------------------------------------------------------
# Quaternion <-> rotation matrix (3x3)
# ----------------------------------------------------------------------
def quat2mat(q):
    """(x, y, z, w) quat → 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < _EPS:
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ]
    )


def mat2quat(mat):
    """3x3 rotation matrix → (x, y, z, w) quaternion. Shepperd's method."""
    M = np.asarray(mat, dtype=np.float64)[:3, :3]
    m00, m01, m02 = M[0, 0], M[0, 1], M[0, 2]
    m10, m11, m12 = M[1, 0], M[1, 1], M[1, 2]
    m20, m21, m22 = M[2, 0], M[2, 1], M[2, 2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif (m00 > m11) and (m00 > m22):
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    return np.array([qx, qy, qz, qw], dtype=np.float64)


# ----------------------------------------------------------------------
# Axis-angle <-> quaternion
# ----------------------------------------------------------------------
def axisangle2quat(vec):
    """Axis * angle (length = angle in rad) → (x, y, z, w) quat."""
    vec = np.asarray(vec, dtype=np.float64)
    angle = np.linalg.norm(vec)
    if angle < _EPS:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = vec / angle
    s = math.sin(angle / 2.0)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2.0)])


def quat2axisangle(q):
    """(x, y, z, w) quat → axis * angle vector."""
    q = quat_normalize(q)
    # Flip sign so w >= 0 (shortest rotation).
    if q[3] < 0:
        q = -q
    angle = 2.0 * math.acos(np.clip(q[3], -1.0, 1.0))
    s = math.sqrt(max(1.0 - q[3] * q[3], 0.0))
    if s < _EPS:
        return np.zeros(3)
    return angle * q[:3] / s


# ----------------------------------------------------------------------
# Euler (sxyz / static x→y→z) <-> matrix
# ----------------------------------------------------------------------
def euler2mat(euler):
    """sxyz Euler angles (rx, ry, rz) → 3x3 rotation matrix."""
    rx, ry, rz = np.asarray(euler, dtype=np.float64)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def mat2euler(mat, axes="sxyz"):
    """3x3 rotation matrix → sxyz Euler angles. Matches robosuite default axes."""
    if axes != "sxyz":
        raise NotImplementedError("Only sxyz axes are supported in this port.")
    M = np.asarray(mat, dtype=np.float64)[:3, :3]
    sy = math.sqrt(M[0, 0] ** 2 + M[1, 0] ** 2)
    if sy > _EPS:
        rx = math.atan2(M[2, 1], M[2, 2])
        ry = math.atan2(-M[2, 0], sy)
        rz = math.atan2(M[1, 0], M[0, 0])
    else:
        rx = math.atan2(-M[1, 2], M[1, 1])
        ry = math.atan2(-M[2, 0], sy)
        rz = 0.0
    return np.array([rx, ry, rz])


def quat2euler(q):
    return mat2euler(quat2mat(q))


def euler2quat(euler):
    return mat2quat(euler2mat(euler))


# ----------------------------------------------------------------------
# 4x4 homogeneous pose <-> (pos, quat)
# ----------------------------------------------------------------------
def pose2mat(pose):
    """(pos (3,), quat (4,)) → 4x4 homogeneous matrix."""
    pos, quat = pose
    H = np.eye(4)
    H[:3, :3] = quat2mat(quat)
    H[:3, 3] = np.asarray(pos, dtype=np.float64)
    return H


def mat2pose(H):
    """4x4 homogeneous matrix → (pos, quat)."""
    H = np.asarray(H, dtype=np.float64)
    return H[:3, 3].copy(), mat2quat(H[:3, :3])


# ----------------------------------------------------------------------
# Quaternion SLERP
# ----------------------------------------------------------------------
def quat_slerp(q0, q1, t, shortestpath=True):
    """Spherical linear interpolation. q0, q1 in (x, y, z, w); t in [0, 1]."""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    d = float(np.dot(q0, q1))
    if shortestpath and d < 0.0:
        d = -d
        q1 = -q1
    if d > 1.0 - _EPS:
        return quat_normalize(q0 + t * (q1 - q0))
    angle = math.acos(np.clip(d, -1.0, 1.0))
    s = math.sin(angle)
    return (math.sin((1.0 - t) * angle) / s) * q0 + (math.sin(t * angle) / s) * q1
