"""REDRED 팔 안무 규칙 (사용자 지적 2026-11-20):
  X 교차 (구간 XW): 두 아래팔이 얼굴·가슴 앞에서 45° 로 엇갈려 X. 교차점 높이는 사람 손 높이를 따른다.
                    왼 아래팔이 앞, 오른 아래팔이 뒤(앞뒤 DEPTH 만큼) — 팔끼리 안 부딪히게. 손목은 일자.
  팔꿈치 받치기 (구간 SW): 오른팔은 몸 옆으로 수평으로 뻗었다가(앞 구간) 아래팔을 세운다(뒷 구간).
                    왼손(손목)은 오른 팔꿈치 바로 아래, 왼 아래팔은 가슴 앞 수평.
  나머지 관절은 입력 그대로, 구간 앞뒤 RAMP 초는 코사인으로 섞는다.
좌표: 몸통 프레임 Fr 행 = 앞·오른쪽·위 (choreo_fix 와 같음). 30 fps CSV (pos3·quat xyzw·관절29 SDK).
사용법: python fix_arms.py human.npy in.csv out.csv
"""
import sys
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

XML = "/home/junhyun/unitree_g1_vibes/RL-shenanigans/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
H = np.load(sys.argv[1]); C = np.loadtxt(sys.argv[2], delimiter=","); OUT = sys.argv[3]
FPS, RAMP = 30, 0.2
XW = [(0.92, 1.68), (2.83, 3.68)]
SW = (9.15, 10.25); SW_RAISE = 9.85        # 이 시각부터 오른 아래팔을 세운다
DEPTH, CROSS_FWD, THETA = 0.05, 0.30, np.radians(45)

m = mj.MjModel.from_xml_path(XML); d = mj.MjData(m)
B = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n)
lim = np.array([m.jnt_range[j] for j in range(1, m.njnt)])
BODY = dict(pel=B("pelvis"), lh=B("left_hip_roll_link"), rh=B("right_hip_roll_link"), sp=B("torso_link"))
A = {s: dict(q=list(range(15, 22)) if s == "L" else list(range(22, 29)), bs=B(f"{n}_shoulder_pitch_link"),
             be=B(f"{n}_elbow_link"), bw=B(f"{n}_wrist_yaw_link")) for s, n in (("L", "left"), ("R", "right"))}
_nm = lambda g: mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
TORSO_G = [g for g in range(1, m.ngeom) if any(t in _nm(g) for t in ("torso", "pelvis", "waist", "hip", "head"))]
for s, n in (("L", "left"), ("R", "right")):
    A[s]["geoms"] = [g for g in range(1, m.ngeom) if _nm(g).startswith(n) and any(t in _nm(g) for t in ("shoulder_roll", "shoulder_yaw", "elbow", "wrist", "hand", "rubber"))]
unit = lambda v: v / np.linalg.norm(v)


def fk(row, q):
    d.qpos[:3] = row[:3]; d.qpos[3:7] = row[[6, 3, 4, 5]]; d.qpos[7:] = q; mj.mj_kinematics(m, d)


def frame(P):
    up = unit(P["sp"] - P["pel"]); r = P["rh"] - P["lh"]; r = unit(r - up * (r @ up))
    return np.stack([np.cross(up, r), r, up])


def mind(ga, gb):
    ft = np.zeros(6); return min(mj.mj_geomDistance(m, d, a, b, 0.1, ft) for a in ga for b in gb)


fk(C[0], C[0, 7:])
L1 = np.linalg.norm(d.xpos[A["L"]["be"]] - d.xpos[A["L"]["bs"]]); L2 = np.linalg.norm(d.xpos[A["L"]["bw"]] - d.xpos[A["L"]["be"]])


def solve(row, q, sides, targets, prev, arm_margin, w_pos=3.0, extra=None):
    """sides 팔들의 관절(7)을 함께 푼다. targets[s] = (팔꿈치 목표, 손목 목표). 손목 pitch·yaw 는 ±0.05 (손 일자)."""
    idx = sum((A[s]["q"] for s in sides), [])
    lo, hi = lim[idx, 0] + 1e-3, lim[idx, 1] - 1e-3
    for i, s in enumerate(sides):
        lo[7 * i + 3] = max(lo[7 * i + 3], np.radians(-5))
        lo[7 * i + 5:7 * i + 7], hi[7 * i + 5:7 * i + 7] = -0.05, 0.05

    def res(x):
        qq = q.copy(); qq[idx] = x; fk(row, qq); r = []
        for s in sides:
            te, tw = targets[s]
            r += list(w_pos * (d.xpos[A[s]["be"]] - te) / L1) + list(w_pos * (d.xpos[A[s]["bw"]] - tw) / L2)
        r += list(0.1 * (x - prev))
        r.append(40 * max(0.0, 0.01 - mind(sum((A[s]["geoms"] for s in sides), []), TORSO_G)))
        if len(sides) == 2:
            r.append(60 * max(0.0, arm_margin - mind(A["L"]["geoms"], A["R"]["geoms"])))
        if extra: r += extra()
        return np.array(r)
    # 앞 프레임 해에서 이어 푼다(갈래가 바뀌면 한 프레임에 수천 °/s 튄다). 잘 안 맞을 때만 다른 출발점
    r0 = least_squares(res, np.clip(prev, lo, hi), bounds=(lo, hi), max_nfev=250)
    if r0.cost > 0.02:
        seeds = [q[idx]] + [lo + (hi - lo) * f for f in RNG.random((4, len(idx)))]
        alt = [least_squares(res, np.clip(s0, lo, hi), bounds=(lo, hi), max_nfev=250) for s0 in seeds]
        best = min(alt, key=lambda r: r.cost)
        if best.cost < 0.5 * r0.cost: r0 = best
    x = r0.x; q = q.copy(); q[idx] = x; return q


def weight(t, w0, w1):
    if w0 <= t <= w1: return 1.0
    dt = min(abs(t - w0), abs(t - w1)); return 0.5 + 0.5 * np.cos(np.pi * min(dt / RAMP, 1.0))


RNG = np.random.default_rng(0)
out = C[:, 7:].copy(); info = []
prev = np.r_[C[0, 7 + 15:7 + 22], C[0, 7 + 22:7 + 29]]
for k in range(len(C)):
    t = k / FPS; row = C[k]; q = row[7:].copy()
    _o = __import__('os').environ.get('ONLY')
    wx = 0.0 if _o == 'support' else max(weight(t, *w) for w in XW); ws = 0.0 if _o == 'x' else weight(t, *SW)
    if wx == 0 and ws == 0:
        prev = np.r_[q[15:22], q[22:29]]; continue
    fk(row, q); Fr = frame({n: d.xpos[i].copy() for n, i in BODY.items()})
    sc = (d.xpos[A["L"]["bs"]] + d.xpos[A["R"]["bs"]]) / 2
    W = lambda v: sc + Fr.T @ np.asarray(v)                       # 몸통 좌표 → 월드
    if wx > 0:
        Fh = frame({n: H[k][i] for n, i in dict(pel=0, lh=1, rh=2, sp=9).items()})
        hsc = (H[k][16] + H[k][17]) / 2; hh = np.mean([(Fh @ (H[k][j] - hsc))[2] for j in (20, 21)])
        # 찌르기: 사람 손 높이(+0.06 위 ~ -0.09 아래)를 0~1 로, 날카롭게(^0.5) — 영상 추정은 진폭을 뭉갠다
        # 박자 = 사람 아래팔 상승각(위 47~62°, 찌를 때 29~33°). 손 높이는 X 가 위에 있을 때도 낮게 나와 틀렸다
        el = np.mean([np.degrees(np.arcsin(np.clip(unit(Fh @ (H[k][w_] - H[k][e_]))[2], -1, 1))) for e_, w_ in ((18, 20), (19, 21))])
        st = np.clip((50 - el) / 18, 0, 1) ** 0.6
        th = np.radians(55 - 35 * st)                                 # 아래팔 상승각: 위 55° → 찌를 때 20°
        hc = -0.02 - 0.18 * st - 0.5 * L2 * np.sin(th) + 0.5 * L2 * np.sin(np.radians(55))
        P = np.array([CROSS_FWD - 0.02 + 0.10 * st, 0.0, hc])          # 찌를 때 앞으로 10 cm
        dL = np.array([0, np.cos(th), np.sin(th)]); dR = np.array([0, -np.cos(th), np.sin(th)])
        tgt = {"L": (W(P + [DEPTH, 0, 0] - dL * L2 / 2), W(P + [DEPTH, 0, 0] + dL * L2 / 2)),
               "R": (W(P - [DEPTH, 0, 0] - dR * L2 / 2), W(P - [DEPTH, 0, 0] + dR * L2 / 2))}
        qx = solve(row, q, ["L", "R"], tgt, prev, 0.008)
        q[15:29] = (1 - wx) * q[15:29] + wx * qx[15:29]
        if wx == 1 and abs(t * 10 - round(t * 10)) < 1e-6:
            fk(row, q); e = {s: Fr @ (d.xpos[A[s]["be"]] - sc) for s in "LR"}; w_ = {s: Fr @ (d.xpos[A[s]["bw"]] - sc) for s in "LR"}
            info.append(f"X {t:4.1f}s 찌르기 {st:.2f} 각 {np.degrees(th):.0f}° 교차점 앞{P[0]:+.2f} 높이{P[2]:+.2f} | 왼팔꿈치 옆{e['L'][1]:+.2f} 왼손 옆{w_['L'][1]:+.2f} 높이{w_['L'][2]:+.2f} | 오른팔꿈치 옆{e['R'][1]:+.2f} 오른손 옆{w_['R'][1]:+.2f} 높이{w_['R'][2]:+.2f} | 팔간 {mind(A['L']['geoms'], A['R']['geoms'])*100:.1f}cm")
    if ws > 0:
        # 오른팔: 팔꿈치 = 어깨 높이, 몸 옆·약간 앞. 앞 구간은 아래팔도 수평으로 옆으로(뻗기), 뒷 구간은 아래팔 수직(세우기)
        s_ext = np.clip((t - SW[0]) / (SW_RAISE - SW[0] - 0.15), 0, 1)       # 0 → 1: 가슴 앞에서 옆으로 펴기
        s_up = np.clip((t - SW_RAISE) / 0.2, 0, 1)
        shR = Fr @ (d.xpos[A["R"]["bs"]] - sc)
        eR = shR + L1 * unit(np.array([0.9 - 0.2 * s_ext, 0.45 + 0.35 * s_ext, 0.0]))   # 몸이 돌아가 있어 몸 기준으로는 앞 대각선
        fa = unit((1 - s_up) * unit(np.array([0.7 - 0.2 * s_ext, 1.0, 0.05])) + s_up * np.array([0.15, 0.1, 1.0]))
        tR = (W(eR), W(eR + L2 * fa))
        qr = solve(row, q, ["R"], {"R": tR}, prev[7:], 0)
        fk(row, qr); eR_w = d.xpos[A["R"]["be"]].copy()
        # 왼손: 오른 팔꿈치 바로 아래(5 cm), 왼 팔꿈치는 가슴 앞 왼쪽 아래 — 아래팔이 가슴 앞을 가로지른다
        twL = eR_w + Fr.T @ np.array([0.0, 0.0, -0.06])
        teL = twL + Fr.T @ (L2 * unit(np.array([0.0, -1.0, -0.3])))     # 왼 아래팔은 가슴 앞을 가로로
        ql = solve(row, qr, ["L"], {"L": (teL, twL)}, prev[:7], 0, w_pos=2.0)
        q[15:29] = (1 - ws) * q[15:29] + ws * ql[15:29]
        if ws == 1 and abs(t * 10 - round(t * 10)) < 1e-6:
            fk(row, q); gap = np.linalg.norm(d.xpos[A["L"]["bw"]] - (d.xpos[A["R"]["be"]] + Fr.T @ np.array([0, 0, -0.06])))
            info.append(f"받치기 {t:4.1f}s 왼손-목표 {gap*100:.1f}cm · 오른팔꿈치 높이(어깨기준) {(Fr @ (d.xpos[A['R']['be']] - sc))[2]:+.2f} · 팔간 {mind(A['L']['geoms'], A['R']['geoms'])*100:.1f}cm")
    out[k] = q; prev = np.r_[q[15:22], q[22:29]]

np.savetxt(OUT, np.concatenate([C[:, :7], out], 1), delimiter=",", fmt="%.6f")
print("\n".join(info))
v = np.degrees(np.abs(np.diff(out[:, 15:], axis=0))).max(1) * FPS
print(f"팔 최대 관절속도 {v.max():.0f}°/s ({np.argmax(v)/FPS:.2f}s)")
