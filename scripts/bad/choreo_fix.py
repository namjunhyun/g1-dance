"""안무 규칙 보정 (영상 1, 16.5~22.5 s): 영상 추출로는 못 잡는 디테일을 규칙으로 넣는다.

  오른팔: 칼각으로 접은 아래팔을 '수평'으로, 손바닥은 바닥을 향하게, 팔꿈치 높이는 사람을 따라
          스르르 내려간다 (사람 팔꿈치 높이: 어깨 +0.04 m → −0.20 m).
  왼팔:   몸통에 붙인다 — 위팔을 어깨 바로 아래로(옆으로 벌어진 성분 0), 아래팔 방향은 사람을 따른다.
  나머지(다리·허리·골반)는 입력 그대로. 구간 앞뒤 0.4 s 는 코사인으로 섞어 잇는다.

사용법: python choreo_fix.py human.npy in.csv out.csv t0 t1
"""
import sys
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

XML = "/home/junhyun/unitree_g1_vibes/RL-shenanigans/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
H = np.load(sys.argv[1]); C = np.loadtxt(sys.argv[2], delimiter=","); out = sys.argv[3]
t0, t1 = float(sys.argv[4]), float(sys.argv[5]); RAMP = 0.4; FPS = 30
ELB_FWD, ELB_OUT, FA_FWD = 1.0, 1.0, 0.6   # 위팔 수평 방향(앞:바깥 비), 아래팔 앞 성분(옆 1 대비)
LEFT_GAP = float(__import__("os").environ.get("LEFT_GAP", "0.6"))   # 왼팔 위팔 옆 성분을 사람의 몇 배로(0=딱 붙임)
m = mj.MjModel.from_xml_path(XML); d = mj.MjData(m)
B = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n)
lim = np.array([m.jnt_range[j] for j in range(1, m.njnt)])
BODY = dict(pel=B("pelvis"), lh=B("left_hip_roll_link"), rh=B("right_hip_roll_link"), sp=B("torso_link"))
R_ = dict(q=list(range(22, 29)), bs=B("right_shoulder_pitch_link"), be=B("right_elbow_link"), bw=B("right_wrist_yaw_link"),
          hs=17, he=19, hw=21, palm=np.array([0, 1, 0]))      # 오른손 손바닥 법선 = 손 링크 로컬 +y
L_ = dict(q=list(range(15, 19)), bs=B("left_shoulder_pitch_link"), be=B("left_elbow_link"), bw=B("left_wrist_yaw_link"),
          hs=16, he=18, hw=20)


def frame(P):
    up = P["sp"] - P["pel"]; up /= np.linalg.norm(up)
    r = P["rh"] - P["lh"]; r -= up * (r @ up); r /= np.linalg.norm(r)
    return np.stack([np.cross(up, r), r, up])                     # 행: 앞·오른쪽·위


def fk(row, q):
    d.qpos[:3] = row[:3]; d.qpos[3:7] = row[[6, 3, 4, 5]]; d.qpos[7:] = q; mj.mj_kinematics(m, d)


unit = lambda v: v / np.linalg.norm(v)
_nm = lambda g: mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
TORSO_G = [g for g in range(1, m.ngeom) if any(t in _nm(g) for t in ("torso", "pelvis", "waist", "hip"))]
for side, a in (("right", R_), ("left", L_)):
    a["geoms"] = [g for g in range(1, m.ngeom) if _nm(g).startswith(side) and any(t in _nm(g) for t in ("shoulder_roll", "shoulder_yaw", "elbow", "wrist", "hand", "rubber"))]


def pen(a, margin=0.01):
    """팔(팔꿈치 아래) geom 이 몸통에 margin 보다 가까우면 벌점(10 × 부족 거리[m])."""
    ft = np.zeros(6)
    dmin = min(mj.mj_geomDistance(m, d, ga, gt, 0.1, ft) for ga in a["geoms"] for gt in TORSO_G)
    return 10.0 * max(0.0, margin - dmin)
fk(C[0], C[0, 7:])
L1 = {k: np.linalg.norm(d.xpos[a["be"]] - d.xpos[a["bs"]]) for k, a in (("R", R_), ("L", L_))}
L2 = {k: np.linalg.norm(d.xpos[a["bw"]] - d.xpos[a["be"]]) for k, a in (("R", R_), ("L", L_))}

out_q = C[:, 7:].copy(); RNG = np.random.default_rng(0)
k0, k1 = int((t0 - RAMP) * FPS), int((t1 + RAMP) * FPS)
prev = {"R": C[k0, 7 + 22:7 + 29].copy(), "L": C[k0, 7 + 15:7 + 19].copy()}
info = []
for k in range(k0, min(k1, len(C), len(H))):
    row = C[k]; q = row[7:].copy(); fk(row, q)
    Fr = frame({n: d.xpos[i].copy() for n, i in BODY.items()})
    Fh = frame({n: H[k][i] for n, i in dict(pel=0, lh=1, rh=2, sp=9).items()})
    up = Fr[2]
    # ---- 오른팔: 팔꿈치는 사람 위팔 방향, 아래팔은 수평(사람 방향의 수직 성분 제거), 손바닥 아래
    # 팔꿈치: 몸 옆 살짝 앞, 높이는 사람 팔꿈치 높이(어깨 기준)를 팔 길이 비율로 줄여 따라간다(스르르 내려감)
    # 아래팔: 수평, 몸 중앙 앞쪽 — 가슴이 두꺼워 바로 앞에 붙이면 몸통과 부딪히므로 앞 성분을 준다
    he = unit(Fh @ (H[k][R_["he"]] - H[k][R_["hs"]]))
    elev = np.arcsin(np.clip(he[2], -1, 1))                       # 사람 위팔이 수평에서 내려간 각도
    hz = np.array([ELB_FWD, ELB_OUT, 0.0]); hz = unit(hz)         # 수평 방향: 옆·살짝 앞
    sh = d.xpos[R_["bs"]].copy(); te = sh + Fr.T @ (np.cos(elev) * hz + np.array([0, 0, np.sin(elev)])) * L1["R"]
    td = Fr.T @ unit(np.array([FA_FWD, -1.0, 0.0]))
    lo, hi = lim[R_["q"], 0] + 1e-3, lim[R_["q"], 1] - 1e-3
    lo[3] = np.radians(30)          # 팔꿈치는 접힌 상태만(뒤로 꺾여 수평을 만드는 해 차단)
    lo[5:7], hi[5:7] = -0.02, 0.02  # 손목 pitch·yaw ≈ 0: 손은 아래팔과 일자. 손바닥 방향은 손목 roll(팔 축 회전)로만

    def res_r(x):
        qq = q.copy(); qq[R_["q"]] = x; fk(row, qq)
        e, w = d.xpos[R_["be"]], d.xpos[R_["bw"]]
        palm = d.xmat[R_["bw"]].reshape(3, 3) @ R_["palm"]
        return np.concatenate([3.0 * (e - te) / L1["R"], 2.0 * (unit(w - e) - td), 0.8 * (palm + up), 0.15 * (x - prev["R"]), [pen(R_)]])

    # 출발점에 민감하다(허리가 1° 달라져도 팔꿈치가 안 내려가는 해로 빠진 적 있음) → 여러 출발점 중 최소 비용
    seeds = [prev["R"], C[k, 7:][R_["q"]]] + [lo + (hi - lo) * f for f in RNG.random((6, 7))]
    sols = [least_squares(res_r, np.clip(x0, lo, hi), bounds=(lo, hi), max_nfev=300) for x0 in seeds]
    xr = min(sols, key=lambda r: r.cost).x
    q[R_["q"]] = xr; prev["R"] = xr
    # ---- 왼팔: 위팔을 몸통 옆에 붙인다(옆 성분 0, 살짝 뒤로), 아래팔은 사람 방향
    fk(row, q)
    v1 = Fh @ (H[k][L_["he"]] - H[k][L_["hs"]]); v1[1] *= LEFT_GAP; v1 = unit(v1)
    v2 = unit(Fh @ (H[k][L_["hw"]] - H[k][L_["he"]]))
    shl = d.xpos[L_["bs"]].copy(); tel = shl + Fr.T @ v1 * L1["L"]; twl = tel + Fr.T @ v2 * L2["L"]
    lo, hi = lim[L_["q"], 0] + 1e-3, lim[L_["q"], 1] - 1e-3
    lo[3] = max(lo[3], 0.0)

    def res_l(x):
        qq = q.copy(); qq[L_["q"]] = x; fk(row, qq)
        return np.concatenate([(d.xpos[L_["be"]] - tel) / L1["L"], (d.xpos[L_["bw"]] - twl) / L2["L"], 0.15 * (x - prev["L"]), [pen(L_)]])

    xl = least_squares(res_l, np.clip(prev["L"], lo, hi), bounds=(lo, hi), max_nfev=300).x
    q[L_["q"]] = xl; prev["L"] = xl
    # ---- 섞기
    t = k / FPS
    wgt = 1.0 if t0 <= t <= t1 else 0.5 - 0.5 * np.cos(np.pi * (1 - min(abs(t - t0), abs(t - t1)) / RAMP))
    arms = R_["q"] + L_["q"]
    out_q[k, arms] = (1 - wgt) * C[k, 7:][arms] + wgt * q[arms]
    if t0 <= t <= t1 and abs((t * 2) - round(t * 2)) < 1e-6:
        fk(row, out_q[k]); e, w = d.xpos[R_["be"]], d.xpos[R_["bw"]]
        palm = d.xmat[R_["bw"]].reshape(3, 3) @ R_["palm"]
        tilt = np.degrees(np.arcsin(np.clip(unit(w - e) @ up, -1, 1)))
        el = Fr @ (e - d.xpos[R_["bs"]])
        lel = Fr @ (d.xpos[L_["be"]] - d.xpos[L_["bs"]])
        info.append(f"{t:5.1f}s 손목roll/p/y {np.degrees(out_q[k,26]):+4.0f}/{np.degrees(out_q[k,27]):+3.0f}/{np.degrees(out_q[k,28]):+3.0f}° 사람위팔각 {np.degrees(elev):+4.0f}° 오른팔꿈치높이 {el[2]:+.2f}m 아래팔기울기 {tilt:+4.0f}° 손바닥-아래 {np.degrees(np.arccos(np.clip(-palm @ up, -1, 1))):3.0f}° 팔꿈치 {np.degrees(out_q[k, 25]):4.0f}° | 왼팔꿈치 옆 {lel[1]:+.2f}m")

np.savetxt(out, np.concatenate([C[:, :7], out_q], 1), delimiter=",", fmt="%.6f")
print("\n".join(info))
