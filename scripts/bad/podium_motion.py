"""포디움에 오른손을 살포시 올렸다 내리는 모션 (SONIC 'podium' 클립 원본, 30 fps CSV 36열).

포디움 1200(H)×700(W)×400(D) mm, 로봇은 포디움 뒤 오른쪽 절반에 선다(사용자 규격 2026-11-18).
좌표는 골반 원점(+x 정면, +y 왼쪽), z 는 바닥 기준. 앞 모서리는 골반 앞 EDGE m.
경로(데카르트, 프레임마다 IK): 서기 → 몸 앞으로 손을 올림(모서리 뒤) → 윗면보다 CLEAR 위로 → 앞으로 내밀기
       → 손바닥을 아래로 해서 윗면에 살포시(손바닥 면이 윗면에 닿는 높이) → 유지 → 같은 길로 되돌아오기.
관절 보간만 하면 손이 포디움 앞면을 지나며 부딪힐 수 있어 데카르트 경로로 간다(데모2 button_press 와 같은 이유).

사용법: python podium_motion.py out.csv   → 끝에 SONIC 멈춤 프레임(50 fps 기준)을 출력
"""
import os
import sys
import numpy as np
import mujoco as mj

M = os.path.expanduser("~/창종설/.claude/worktrees/g1-emotional-demo/g1/motion")
sys.path.insert(0, M)
from hand_ik import FPS, Arm, CSV_JOINTS, smooth_step  # noqa: E402
import json  # noqa: E402

TOP, EDGE, HAND_X, HAND_Y, CLEAR = 1.20, 0.28, 0.38, -0.15, 0.10   # 모서리 26 cm: 차렷 손이 골반 앞 19 cm 라 20 cm 면 앞면에 닿는다
T_PRE, T_UP, T_HOLD, T_DOWN, T_POST = 0.5, 3.0, 0.6, 3.0, 0.6
SIDE = "right"


def standby_row():
    """출발·복귀 자세. PODIUM_START(json: 관절이름→rad, _pelvis_z) 가 있으면 그 자세 — SONIC 보행 모드로 서 있는 자세를
    시뮬에서 잰 것. 없으면 BeyondMimic 기본 자세(무릎 38°). SONIC 에서 K 를 누르면 두 자세 차이(무릎 30°·팔꿈치 28°·어깨 yaw 33°)를
    한 번에 메우느라 팔꿈치가 9.9 rad/s 로 튀었다(2026-11-21)."""
    row = np.zeros(36); row[6] = 1.0
    st = os.environ.get("PODIUM_START")
    if st:
        sp = json.load(open(st)); row[2] = sp["_pelvis_z"]
        row[7:] = [sp[n if n.endswith("_joint") else n + "_joint"] for n in CSV_JOINTS]
        return row
    meta = json.load(open(os.path.join(M, "..", "deploy", "g1_tracking_policy_meta.json")))
    sb = dict(zip(meta["joint_names"], meta["default_joint_pos"]))
    row[2] = 0.76
    row[7:] = [sb[n] for n in CSV_JOINTS]
    return row


arm = Arm()
row0 = standby_row()
arm.set(row0)
th = arm.hand[SIDE][3]
p0, _ = arm.palm(SIDE)
down = np.array([0, 0, -1.0])
touch = np.array([HAND_X, HAND_Y, TOP + th / 2])
# 도착 자세(손 얹음)를 먼저 정확히 풀고, 거기서 거꾸로 위 → 모서리 쪽 → 몸 앞 아래 → 서기 손 위치로 풀어 나간 뒤 뒤집는다.
# 앞에서부터 풀면 '모서리 뒤 머리 위·손바닥 아래' 같은 불가능한 자세를 거치거나 해가 갈라져 튄다(실측 51 rad/s).
q_touch = arm.solve(row0, SIDE, touch, down, w_ori=0.5, iters=500)
# (목표점, 손바닥-아래 가중치 시작→끝): 가중치를 구간 안에서 서서히 줄인다 — 구간 경계에서 갑자기 끄면 손목이 한 프레임에 뒤집혔다(15 rad/s)
back = [(touch + np.array([0, 0, CLEAR]), (0.5, 0.5)),                       # 위로 들기(손바닥 아래 유지)
        (np.array([EDGE - 0.02, HAND_Y - 0.03, TOP + th / 2 + CLEAR]), (0.5, 0.25)),  # 모서리 위까지 당기기
        (np.array([EDGE - 0.06, HAND_Y - 0.05, 1.00]), (0.25, 0.05))]       # 모서리 뒤로 내리기
# 마지막(모서리 뒤 → 차렷)은 IK 를 안 쓰고 관절 보간 — 손바닥 조건을 다 풀면 어깨 yaw 해가 한 프레임에 49→−10° 뒤집혔다
seg_t = np.array([0.6, 0.8, 0.8]) / 3.0 * (T_UP - 0.8)
rows, cur, prev_p = [q_touch.copy()], q_touch.copy(), touch
for (p, (w0, w1)), tt in zip(back, seg_t):
    n = int(round(tt * FPS))
    for k in range(n):
        s_ = smooth_step((k + 1) / n); w = w0 + s_ * (w1 - w0)
        cur = arm.solve(cur, SIDE, prev_p + s_ * (p - prev_p), down if w > 0 else None, w_ori=max(w, 1e-3),
                        iters=120, q_ref=q_touch, lam=0.03)
        rows.append(cur.copy())
    prev_p = p
# 마지막(모서리 뒤 → 차렷): 위치만 맞추되 팔을 차렷 자세 쪽으로 강하게 당긴다(lam 0.3) — 해가 한 갈래로 이어지고,
# 관절 보간처럼 손이 앞으로 크게 돌아 포디움 앞면을 지나가지도 않는다(관절 보간은 윗면 아래 45 cm 까지 침범).
n_end = int(0.8 * FPS); p_from = prev_p; q_from = cur.copy()
for k in range(n_end):
    s_ = smooth_step((k + 1) / n_end)
    q_ref = q_from + s_ * (row0 - q_from)                              # 당기는 기준도 서서히 차렷으로(갑자기 바꾸면 한 프레임에 튄다)
    cur = arm.solve(cur, SIDE, p_from + s_ * (p0 - p_from), None, iters=120, q_ref=q_ref, lam=0.05 + 0.4 * s_)
    rows.append(cur.copy())
rows.append(row0.copy())
up = np.array(rows[::-1])                                              # 서기 → 손 얹기
pre = np.repeat(row0[None], int(T_PRE * FPS), 0)
hold = np.repeat(up[-1:], int(T_HOLD * FPS), 0)
post = np.repeat(row0[None], int(T_POST * FPS), 0)
out = np.vstack([pre, up, hold, up[::-1], post])
np.savetxt(sys.argv[1], out, delimiter=",", fmt="%.6f")

# 검사: 닿는 점 오차, 손바닥 기울기, 접근 중 팔이 포디움을 뚫는지(모서리 앞 x>EDGE 에서 팔·손이 윗면보다 아래면 충돌)
arm.set(up[-1]); pe, ne = arm.palm(SIDE)
err = np.linalg.norm(pe - touch) * 1000; tilt = np.degrees(np.arccos(np.clip(-ne[2], -1, 1)))
bodies = [mj.mj_name2id(arm.m, mj.mjtObj.mjOBJ_BODY, f"{SIDE}_{b}") for b in ("elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link")]
low = 9.0
for r in up[:-1]:
    arm.set(r)
    for x, _, z in [arm.d.xpos[b] for b in bodies] + [arm.palm(SIDE)[0] - np.array([0, 0, th / 2])]:
        if x > EDGE:
            low = min(low, z - TOP)
jmax = np.abs(np.diff(out[:, 7:], axis=0)).max() * FPS
hold50 = int(round((len(pre) + len(up) + len(hold) / 2) / FPS * 50))
print(f"{len(out)} 프레임 ({len(out)/FPS:.1f}s) · 닿는 점 오차 {err:.1f} mm · 손바닥 기울기 {tilt:.1f}° · "
      f"모서리 앞 팔 최저 높이(윗면 기준) {low*100:+.1f} cm · 관절속도 최대 {jmax:.2f} rad/s")
print(f"SONIC_PODIUM_HOLD={hold50}")
