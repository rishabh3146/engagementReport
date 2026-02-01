import numpy as np

TORSO_FORWARD_VEC = np.array([0, 1], float)
HEAD_FORWARD_VEC  = np.array([0, -1], float)

def angle_between(v1, v2):
    v1 = v1 / (np.linalg.norm(v1) + 1e-6)
    v2 = v2 / (np.linalg.norm(v2) + 1e-6)
    dot = np.clip(np.dot(v1, v2), -1, 1)
    return np.degrees(np.arccos(dot))

def compute_h_b(kps):
    nose = kps[0]
    l_sh, r_sh = kps[5], kps[6]
    l_hip, r_hip = kps[11], kps[12]

    if (np.any(nose == 0) or np.any(l_sh == 0) or np.any(r_sh == 0) or
        np.any(l_hip == 0) or np.any(r_hip == 0)):
        return None, None, None

    shoulder_mid = (l_sh + r_sh) / 2
    hip_mid = (l_hip + r_hip) / 2

    head_vec = nose - shoulder_mid
    torso_vec = hip_mid - shoulder_mid

    head_angle = angle_between(head_vec, HEAD_FORWARD_VEC)
    torso_angle = angle_between(torso_vec, TORSO_FORWARD_VEC)

    h = max(0.0, 1.0 - (head_angle / 70.0) ** 2)
    b = max(0.0, 1.0 - (torso_angle / 80.0) ** 2)

    return h, b, shoulder_mid
