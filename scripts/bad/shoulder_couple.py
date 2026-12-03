"""어깨 들썩임: 허리 '빠른 성분'(0.5 Hz 이상)을 양 어깨 pitch·roll 에 k 배로 실어, 몸통이 튈 때 팔이 같이 들썩이게 한다.
G1 은 쇄골·견갑골 관절이 없어 어깨를 '으쓱' 올릴 수 없으므로 팔 시작 각도로 대신한다.
  허리 pitch(앞뒤) → 양 어깨 pitch 같은 방향, 허리 roll(옆) → 어깨 roll 을 좌우 반대로(기울어진 쪽 어깨가 내려가는 느낌)
사용법: python shoulder_couple.py in.csv out.csv [k]"""
import sys, numpy as np, mujoco as mj
from scipy.signal import butter, filtfilt
C = np.loadtxt(sys.argv[1], delimiter=","); k = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
b, a = butter(2, 0.5 / 15.0)
w = C[:, 7 + 12:7 + 15]; fast = w - filtfilt(b, a, w, axis=0)          # yaw, roll, pitch
LSP, LSR, RSP, RSR = 7 + 15, 7 + 16, 7 + 22, 7 + 23
m = mj.MjModel.from_xml_path("/home/junhyun/unitree_g1_vibes/RL-shenanigans/unitree_mujoco/unitree_robots/g1/scene_29dof.xml")
d = mj.MjData(m); lim = np.array([m.jnt_range[j] for j in range(1, m.njnt)])
nm = lambda g: mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
TORSO = [g for g in range(1, m.ngeom) if any(t in nm(g) for t in ("torso", "pelvis", "waist", "hip"))]
ARM = {s: [g for g in range(1, m.ngeom) if nm(g).startswith(s) and any(t in nm(g) for t in ("shoulder_roll", "shoulder_yaw", "elbow", "wrist", "hand", "rubber"))] for s in ("left", "right")}
ft = np.zeros(6)


def gap(row, side):
    d.qpos[:3] = row[:3]; d.qpos[3:7] = row[[6, 3, 4, 5]]; d.qpos[7:] = row[7:]; mj.mj_kinematics(m, d)
    return min(mj.mj_geomDistance(m, d, a, t, 0.1, ft) for a in ARM[side] for t in TORSO)


cut = 0
for i in range(len(C)):                        # 겹치면 그 팔의 들썩임을 절반씩 줄여 본다(원래보다 나빠지지 않게)
    for side, (P, R) in (("left", (LSP, LSR)), ("right", (RSP, RSR))):
        base = C[i].copy(); g0 = gap(base, side)
        for f in (1.0, 0.5, 0.25, 0.0):
            r = base.copy(); r[P] += f * k * fast[i, 2]; r[R] += f * k * fast[i, 1]
            r[7:] = np.clip(r[7:], lim[:, 0], lim[:, 1])
            if gap(r, side) >= min(g0, 0.0) - 1e-4:
                break
        cut += f < 1.0; C[i] = r
print(f"겹쳐서 줄인 경우 {cut}회 / {2 * len(C)}")
np.savetxt(sys.argv[2], C, delimiter=",", fmt="%.6f")
print(f"어깨 들썩임 k={k} · 더해진 진폭 표준편차 pitch {np.degrees(k*fast[:,2].std()):.1f}° roll {np.degrees(k*fast[:,1].std()):.1f}°")
