"""한 발 서기 균형 보정: 한 발이 뜬 구간에서 무게중심(CoM) 바닥 투영을 딛는 발 위로 옮긴다.
방법: 골반(루트) xy 를 CoM 이 발 중심에 오도록 옮기고, 두 다리 관절(각 6)을 다시 풀어 두 발의
      월드 자세(위치·방향)를 원래대로 고정한다(딛는 발은 바닥에 그대로, 차는 발은 원래 궤적 그대로).
      2회 반복(다리를 풀면 CoM 이 조금 바뀜). 구간 앞뒤 RAMP 초는 코사인으로 섞고, 옮김량은 저역 필터.
한 발 구간 = 한 발 높이 > 바닥 + LIFT 이고 다른 발 < 바닥 + STANCE 가 MIN_DUR 초 이상.
사용법: python fix_balance.py in.csv out.csv
"""
import sys
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt

XML = "/home/junhyun/unitree_g1_vibes/RL-shenanigans/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
C = np.loadtxt(sys.argv[1], delimiter=","); OUT = sys.argv[2]; FPS = 30
LIFT, STANCE, RAMP, FOOT_FWD = 0.07, 0.035, 0.3, 0.03
MIN_DUR = float(__import__("os").environ.get("MIN_DUR", "0.5"))   # 이보다 짧은 한 발 구간은 건드리지 않는다
m = mj.MjModel.from_xml_path(XML); d = mj.MjData(m)
F = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in ("left", "right")]
lim = np.array([m.jnt_range[j] for j in range(1, m.njnt)])
LEG = [list(range(0, 6)), list(range(6, 12))]


def fk(row, q=None):
    d.qpos[:3] = row[:3]; d.qpos[3:7] = row[[6, 3, 4, 5]]; d.qpos[7:] = row[7:] if q is None else q
    mj.mj_kinematics(m, d); mj.mj_comPos(m, d)


N = len(C); fp = np.zeros((N, 2, 3)); fR = np.zeros((N, 2, 3, 3)); com = np.zeros((N, 3))
for k in range(N):
    fk(C[k]); com[k] = d.subtree_com[1]
    for i in range(2): fp[k, i] = d.xpos[F[i]]; fR[k, i] = d.xmat[F[i]].reshape(3, 3)
g = np.percentile(fp[:, :, 2], 2)                                 # 딛은 발목 링크 높이(바닥)
stance = np.full(N, -1)
for i in range(2):
    up = (fp[:, 1 - i, 2] > g + LIFT) & (fp[:, i, 2] < g + STANCE)
    stance[up] = i
# 짧은 구간 제거 + 구간 사이 짧은 끊김 메우기
def runs(mask):
    r, s = [], None
    for k, v in enumerate(np.r_[mask, False]):
        if v and s is None: s = k
        if not v and s is not None: r.append((s, k)); s = None
    return r
segs = []
for i in range(2):
    rr = [(a, b) for a, b in runs(stance == i)]
    merged = []
    for a, b in rr:
        if merged and a - merged[-1][1] < int(0.2 * FPS): merged[-1] = (merged[-1][0], b)
        else: merged.append((a, b))
    segs += [(a, b, i) for a, b in merged if (b - a) / FPS >= MIN_DUR]
segs.sort()
_W = __import__("os").environ.get("WINDOW")              # "시작,끝"(CSV 초) — 이 안의 구간만 보정
if _W:
    _a, _b = (float(x) * FPS for x in _W.split(","))
    segs = [s_ for s_ in segs if s_[0] >= _a and s_[1] <= _b]
w = np.zeros(N); side = np.full(N, -1)
for a, b, i in segs:
    for k in range(N):
        dt = 0 if a <= k < b else min(abs(k - a), abs(k - (b - 1))) / FPS
        wk = 0.5 + 0.5 * np.cos(np.pi * min(dt / RAMP, 1)) if dt < RAMP else 0
        if wk > w[k]: w[k], side[k] = wk, i
GATE = float(__import__("os").environ.get("GATE", "1.0"))   # 차는 발이 바닥에 있을 때 옮김 비율
MAXS = float(__import__("os").environ.get("MAXS", "0.12"))   # 골반 옮김 한도


def leg_ik(row, q, i, p, R, q0):
    idx = LEG[i]; lo, hi = lim[idx, 0] + 1e-3, lim[idx, 1] - 1e-3
    def res(x):
        qq = q.copy(); qq[idx] = x; fk(row, qq)
        E = d.xmat[F[i]].reshape(3, 3).T @ R
        return np.r_[(d.xpos[F[i]] - p) * 10, 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]), 0.02 * (x - q0[idx])]
    x = least_squares(res, np.clip(q[idx], lo, hi), bounds=(lo, hi), max_nfev=300).x; q = q.copy(); q[idx] = x
    return q, np.linalg.norm(res(x)[:3]) / 10


def com_err(rows):
    """각 프레임 (딛는 발 중심 - CoM) xy, 한 발 구간 밖은 0."""
    e = np.zeros((N, 2))
    for k in range(N):
        if side[k] < 0: continue
        fk(rows[k]); i = side[k]
        tgt = d.xpos[F[i]] + d.xmat[F[i]].reshape(3, 3) @ np.array([FOOT_FWD, 0, 0])
        e[k] = tgt[:2] - d.subtree_com[1][:2]
    return e


b_, a_ = butter(2, 1.0 / (FPS / 2))
# 발 높이 → 고정 가중(0 고정, 1 원래 관절). 빨리 착지하면 한 프레임에 바뀌어 무릎이 튀므로 시간으로 편다(최댓값 창 → 평균)
ALPHA = np.clip((fp[:, :, 2] - (g + STANCE)) / 0.06, 0, 1)
for i in range(2):
    a0 = np.pad(ALPHA[:, i], 4, mode="edge"); mn = np.array([a0[j:j + 9].min() for j in range(N)])
    a0 = np.pad(mn, 4, mode="edge"); ALPHA[:, i] = np.convolve(a0, np.ones(9) / 9, "valid")
shift = np.zeros((N, 2)); out = C.copy(); errs = [0.0]
for it in range(3):
    e = com_err(out) * w[:, None]
    shift = shift + (0.9 if it else 1.0) * filtfilt(b_, a_, e, axis=0)
    shift *= np.minimum(1, MAXS / np.maximum(np.linalg.norm(shift, axis=1), 1e-9))[:, None]
    # 구간 경계에서 0 으로 부드럽게 + 차는 발이 아직 바닥에 있으면 35% 만 옮긴다(미리 다 옮기면 그 다리가 쭉 펴졌다가 튄다)
    sw = np.array([ALPHA[k, 1 - side[k]] if side[k] >= 0 else 0.0 for k in range(N)])
    shift *= (w * (GATE + (1 - GATE) * sw))[:, None]
    out = C.copy(); qprev = None
    for k in range(N):
        if not np.any(shift[k]): qprev = None; continue
        row = C[k].copy(); row[:2] += shift[k]
        q = C[k, 7:].copy() if qprev is None else np.r_[qprev[:12], C[k, 19:]]
        for i in range(2):
            # 바닥 발은 고정(IK), 뜬 발은 원래 관절 — 높이에 따라 부드럽게 섞는다(문턱에서 무릎이 튀었다)
            al = ALPHA[k, i]
            orig = C[k, 7 + LEG[i][0]:7 + LEG[i][-1] + 1]
            if al < 1:
                q, ek = leg_ik(row, q, i, fp[k, i], fR[k, i], C[k, 7:])
                if al == 0: errs.append(ek)
                q[LEG[i]] = (1 - al) * q[LEG[i]] + al * orig
            else:
                q[LEG[i]] = orig
        out[k, :2] = row[:2]; out[k, 7:] = q; qprev = q
moved = np.linalg.norm(shift, axis=1)

# 검사
rep = []
for a, b, i in segs:
    dd = []
    for k in range(a, b):
        fk(out[k]); c = d.subtree_com[1]; R = d.xmat[F[i]].reshape(3, 3)
        dd.append(R.T @ (c - d.xpos[F[i]]))
    dd = np.array(dd) * 100
    d0 = []
    for k in range(a, b):
        fk(C[k]); d0.append(d.xmat[F[i]].reshape(3, 3).T @ (d.subtree_com[1] - d.xpos[F[i]]))
    d0 = np.array(d0) * 100
    rep.append(f"{'왼' if i == 0 else '오른'}발 {a/FPS:.2f}~{b/FPS:.2f}s · CoM-발(앞,옆) 평균|90분위 보정 전 앞 {np.abs(d0[:,0]-FOOT_FWD*100).mean():.1f}|{np.percentile(np.abs(d0[:,0]-FOOT_FWD*100),90):.1f} 옆 {np.abs(d0[:,1]).mean():.1f}|{np.percentile(np.abs(d0[:,1]),90):.1f} → 후 앞 {np.abs(dd[:,0]-FOOT_FWD*100).mean():.1f}|{np.percentile(np.abs(dd[:,0]-FOOT_FWD*100),90):.1f} 옆 {np.abs(dd[:,1]).mean():.1f}|{np.percentile(np.abs(dd[:,1]),90):.1f} cm")
np.savetxt(OUT, out, delimiter=",", fmt="%.6f")
v = np.degrees(np.abs(np.diff(out[:, 7:19], axis=0))).max(1) * FPS; v0 = np.degrees(np.abs(np.diff(C[:, 7:19], axis=0))).max(1) * FPS
print("\n".join(rep)); print(f"골반 옮김 최대 {max(moved)*100:.1f} cm · 발 고정 오차 최대 {max(errs)*1000:.1f} mm · 다리 최대 관절속도 {v0.max():.0f} → {v.max():.0f}°/s")
