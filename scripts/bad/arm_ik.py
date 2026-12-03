"""팔 전용 IK: GMR 결과에서 팔 네 관절(어깨 pitch·roll·yaw, 팔꿈치)만 다시 푼다.

목표 = 사람(GVHMR SMPL) 위팔·아래팔 '방향'을 몸통 좌표계로 옮겨, 로봇 어깨에서 로봇 팔 길이만큼 뻗은 점.
(영상 추출에서 관절 위치는 정확하고 팔 비틀림 회전은 부정확하다는 걸 확인했으므로 위치만 쓴다.)
제약 = 실제 G1 가동 범위, 앞 프레임에서 크게 벗어나지 않게(연속성), 손목 3관절·다리·몸통은 GMR 값 유지.

사용법: python arm_ik.py human.npy gmr.pkl out.csv
"""
import pickle
import sys
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

XML = "/home/junhyun/unitree_g1_vibes/RL-shenanigans/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
W_JUMP = 0.01      # 해 고르기: 90° 바꾸려면 위치 오차가 0.025 넘게 줄어야 한다
W_PREV = 0.15      # 앞 프레임 대비 변화 벌점 (rad 당, 위치 잔차는 팔 길이로 나눠 무차원)
H = np.load(sys.argv[1]); d0 = pickle.load(open(sys.argv[2], "rb")); out = sys.argv[3]
RP, RQ, DQ = d0["root_pos"], d0["root_rot"], d0["dof_pos"].copy()       # root_rot xyzw
N = min(len(H), len(DQ))
m = mj.MjModel.from_xml_path(XML); d = mj.MjData(m)
B = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n)
SIDE = {"left": dict(q=[15, 16, 17, 18], hs=16, he=18, hw=20), "right": dict(q=[22, 23, 24, 25], hs=17, he=19, hw=21)}
for s, v in SIDE.items():
    v.update(bs=B(f"{s}_shoulder_pitch_link"), be=B(f"{s}_elbow_link"), bw=B(f"{s}_wrist_yaw_link"))
lim = np.array([m.jnt_range[j] for j in range(1, m.njnt)])             # SDK 29 순서 = 모델 관절 순서
BODY = dict(pel=B("pelvis"), lh=B("left_hip_roll_link"), rh=B("right_hip_roll_link"), sp=B("torso_link"))
HB = dict(pel=0, lh=1, rh=2, sp=9)
# 몸통 침투 벌점: G1 몸통이 사람보다 넓어 사람처럼 팔을 붙이면 위팔이 옆구리를, 손목이 골반을 뚫는다
_nm = lambda g: mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
TORSO_G = [g for g in range(1, m.ngeom) if any(t in _nm(g) for t in ("torso", "pelvis", "waist", "hip"))]
for s, v in SIDE.items():
    v["geoms"] = [g for g in range(1, m.ngeom) if _nm(g).startswith(s) and any(t in _nm(g) for t in ("shoulder_roll", "shoulder_yaw", "elbow", "wrist", "hand", "rubber"))]


def pen(v, margin=0.01):
    ft = np.zeros(6)
    dmin = min(mj.mj_geomDistance(m, d, a, b, 0.1, ft) for a in v["geoms"] for b in TORSO_G)
    return 10.0 * max(0.0, margin - dmin)


def frame(P):
    up = P["sp"] - P["pel"]; up /= np.linalg.norm(up)
    r = P["rh"] - P["lh"]; r -= up * (r @ up); r /= np.linalg.norm(r)
    return np.stack([np.cross(up, r), r, up])                         # 행: 앞·오른쪽·위


def fk(k, q):
    d.qpos[:3] = RP[k]; d.qpos[3:7] = RQ[k][[3, 0, 1, 2]]; d.qpos[7:] = q
    mj.mj_kinematics(m, d)


# 로봇 팔 길이(기본 자세)
fk(0, DQ[0])
for v in SIDE.values():
    v["L1"] = np.linalg.norm(d.xpos[v["be"]] - d.xpos[v["bs"]]); v["L2"] = np.linalg.norm(d.xpos[v["bw"]] - d.xpos[v["be"]])

RNG = np.random.default_rng(0); restarts = []
Q = DQ.copy(); prev = {s: DQ[0][v["q"]].copy() for s, v in SIDE.items()}; cost = []
for k in range(N):
    fk(k, Q[k])
    Fr = frame({n: d.xpos[i].copy() for n, i in BODY.items()})
    Fh = frame({n: H[k][i] for n, i in HB.items()})
    for s, v in SIDE.items():
        u1 = Fh @ (H[k][v["he"]] - H[k][v["hs"]]); u1 /= np.linalg.norm(u1)
        u2 = Fh @ (H[k][v["hw"]] - H[k][v["he"]]); u2 /= np.linalg.norm(u2)
        sh = d.xpos[v["bs"]].copy()
        te = sh + Fr.T @ u1 * v["L1"]; tw = te + Fr.T @ u2 * v["L2"]
        lo, hi = lim[v["q"], 0] + 1e-3, lim[v["q"], 1] - 1e-3
        lo[3] = max(lo[3], np.radians(-10))   # 팔꿈치 과신전은 −10° 까지만 (G1 은 −60° 까지 허용해 뒤집힌 해가 나온다)

        def res(x, v=v, k=k, te=te, tw=tw, s=s):
            q = Q[k].copy(); q[v["q"]] = x; fk(k, q)
            return np.concatenate([(d.xpos[v["be"]] - te) / v["L1"], (d.xpos[v["bw"]] - tw) / v["L2"], W_PREV * (x - prev[s]), [pen(v)]])

        # 앞 프레임에서 출발해 먼저 풀고, 위치가 크게 안 맞으면(국소해에 갇힘) 여러 출발점에서 다시 푼다.
        # 고를 때 점수 = 위치 오차 + 앞 프레임과의 거리. 팔을 거의 펴면 어깨 yaw 가 위치를 안 바꿔서
        # 위치만 보면 아무 yaw 나 골라 프레임마다 튄다(실측 최대 286°).
        pos_err = lambda x: np.sum(res(x)[:6] ** 2)
        score = lambda x: pos_err(x) + W_JUMP * np.sum((x - prev[s]) ** 2)
        r = least_squares(res, np.clip(prev[s], lo, hi), bounds=(lo, hi), xtol=1e-6, max_nfev=200)
        best = r.x
        if pos_err(best) > 0.02:
            seeds = [DQ[k][v["q"]], np.zeros(4)] + [lo + (hi - lo) * f for f in RNG.random((12, 4))]
            for x0 in seeds:
                r2 = least_squares(res, np.clip(x0, lo, hi), bounds=(lo, hi), xtol=1e-6, max_nfev=200)
                if score(r2.x) < score(best):
                    best = r2.x
            restarts.append(k)
        Q[k][v["q"]] = best; prev[s] = best; cost.append(pos_err(best))

rows = np.concatenate([RP[:N], RQ[:N], Q[:N]], 1)                    # pos3 · quat xyzw · 29
np.savetxt(out, rows, delimiter=",", fmt="%.6f")
print(f"{N}프레임 → {out} · 평균 위치오차 {np.mean(cost):.4f} · 재시작 {len(restarts)}회")
