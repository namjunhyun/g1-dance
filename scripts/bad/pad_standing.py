"""학습용 앞뒤 서기 구간 붙이기 (30 fps CSV: pos3 · quat xyzw · 관절 29 SDK 순서).

  앞: 기본 서기 자세로 HOLD0 초 서 있다가 → IN 초 동안 춤 첫 프레임으로 코사인 보간
  뒤: 춤 마지막 프레임에서 → OUT 초 동안 기본 서기 자세로 보간 → HOLD1 초 서 있기
기본 서기 자세 = 정책 meta 의 default_joint_pos. 몸통은 위치·방향(yaw)만 따라가고 기울기는 0, 골반 높이는 0.78 m 로 맞춘다.
사용법: python pad_standing.py in.csv out.csv
"""
import json
import sys
import numpy as np

import os
FPS, HOLD0, IN, OUT, HOLD1, Z_STAND = 30, 1.0, float(os.environ.get("PAD_IN", "1.0")), float(os.environ.get("PAD_OUT", "1.8")), 1.5, 0.78
# FACE_YAW(rad): 앞뒤 서기 자세가 바라볼 방향. 없으면 춤 첫/끝 프레임 방향. SONIC 은 재생 시작 때 참조 첫 프레임 방향을
# 로봇 현재 방향에 맞추므로, 원본 영상의 '카메라 정면' 을 넣어야 로봇이 관객 정면 기준으로 춘다(BAD 첫 자세가 정면에서 −53°).
FACE_YAW = float(os.environ["FACE_YAW"]) if os.environ.get("FACE_YAW") else None
C = np.loadtxt(sys.argv[1], delimiter=",")
meta = json.load(open("/home/junhyun/g1_dance_deploy/g1_tracking_policy_meta.json"))
SDK = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
       "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
       "waist_yaw", "waist_roll", "waist_pitch",
       "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll",
       "left_wrist_pitch", "left_wrist_yaw",
       "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll",
       "right_wrist_pitch", "right_wrist_yaw"]
I = meta["joint_names"]
q_std = np.array([meta["default_joint_pos"][I.index(n + "_joint")] for n in SDK])


def yaw_only(qxyzw):
    x, y, z, w = qxyzw
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([0, 0, np.sin(yaw / 2), np.cos(yaw / 2)])


def slerp(a, b, t):
    dt = a @ b
    if dt < 0:
        b, dt = -b, -dt
    if dt > 0.9995:
        r = a + t * (b - a); return r / np.linalg.norm(r)
    th = np.arccos(dt); return (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)


def stand_row(ref):
    q = np.array([0, 0, np.sin(FACE_YAW / 2), np.cos(FACE_YAW / 2)]) if FACE_YAW is not None else yaw_only(ref[3:7])
    return np.r_[ref[0], ref[1], Z_STAND, q, q_std]


def blend(a, b, n):
    out = []
    for k in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * k / n)
        out.append(np.r_[a[:3] + s * (b[:3] - a[:3]), slerp(a[3:7], b[3:7], s), a[7:] + s * (b[7:] - a[7:])])
    return np.array(out)


s0, s1 = stand_row(C[0]), stand_row(C[-1])
pre = np.vstack([np.repeat(s0[None], int(HOLD0 * FPS), 0), blend(s0, C[0], int(IN * FPS))[:-1]])
post = np.vstack([blend(C[-1], s1, int(OUT * FPS)), np.repeat(s1[None], int(HOLD1 * FPS), 0)])
out = np.vstack([pre, C, post])
np.savetxt(sys.argv[2], out, delimiter=",", fmt="%.6f")
v = np.abs(np.diff(np.degrees(out[:, 7:]), axis=0)).max(1) * FPS
print(f"{len(C)} → {len(out)} 프레임 ({len(out)/FPS:.1f}s) · 앞 {len(pre)} · 뒤 {len(post)} · "
      f"시작 1초 최대 관절속도 {v[:30].max():.0f}°/s · 끝 1초 {v[-30:].max():.0f}°/s · 붙인 곳 최대 {max(v[len(pre)-2:len(pre)+1].max(), v[len(pre)+len(C)-2:len(pre)+len(C)+1].max()):.0f}°/s")
