"""리타게팅된 모션이 학습할 가치가 있는지 판정한다.

학습은 5시간이다. 리타게팅이 망가졌으면 그 5시간이 통째로 낭비된다.
제로투(실기 완주 확인)를 기준선으로 두고 나란히 찍는다.
exit 0 = 학습으로 진행, exit 1 = 중단.
"""
import json, os, sys
import numpy as np

NPZ = sys.argv[1]
META = os.path.expanduser("~/g1_dance_deploy/g1_tracking_policy_meta.json")
REF = os.path.expanduser("~/whole_body_tracking/motions/zerotwo_twist2.npz")

meta = json.load(open(META))
I = meta["joint_names"]
LIM = np.asarray(meta["joint_pos_limits"])          # (29, 2)


def summarize(path):
    M = np.load(path)
    q = M["joint_pos"]                               # (T, 29) Isaac BFS 순서
    qd = M["joint_vel"]
    bp = M["body_pos_w"]                             # (T, nbody, 3)
    fps = int(np.atleast_1d(M["fps"])[0])
    names = meta["body_names"]
    feet = [names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")
            if n in names]
    pel = names.index("pelvis") if "pelvis" in names else 0
    # 초과 "비율" 만 보면 오판한다 — GMR IK 가 한계에 딱 붙여 풀어서
    # 부동소수점 마지막 자리가 넘치는 프레임이 수십 %가 된다(실측 최대 0.000014°).
    # 물리적으로 의미 있는 크기(TOL)를 넘는 것만 초과로 센다.
    TOL = np.radians(0.5)
    ex = np.maximum(LIM[:, 0] - q, 0) + np.maximum(q - LIM[:, 1], 0)
    over = ex > TOL
    return dict(
        T=q.shape[0], fps=fps, sec=q.shape[0] / fps,
        nan=int(np.isnan(q).sum() + np.isnan(bp).sum()),
        over_frac=float(over.any(axis=1).mean()),
        over_joints=[I[j] for j in np.where(over.any(axis=0))[0]],
        over_deg=float(np.degrees(ex.max())),
        qd_max=float(np.abs(qd).max()),
        qd_p99=float(np.percentile(np.abs(qd), 99)),
        pel_min=float(bp[:, pel, 2].min()), pel_max=float(bp[:, pel, 2].max()),
        foot_max=float(max(bp[:, f, 2].max() for f in feet)) if feet else float("nan"),
        foot_med=float(np.median([bp[:, f, 2] for f in feet])) if feet else float("nan"),
    )


a = summarize(NPZ)
b = summarize(REF) if os.path.exists(REF) else None

def row(k, fmt, unit=""):
    va = fmt.format(a[k])
    vb = fmt.format(b[k]) if b else "—"
    print(f"  {k:12s} {va:>10s}{unit}   (제로투 {vb}{unit})")

print(f"  프레임 {a['T']} · {a['fps']} fps · {a['sec']:.1f}초"
      + (f"   (제로투 {b['T']} · {b['sec']:.1f}초)" if b else ""))
row("qd_max", "{:.2f}", " rad/s")
row("qd_p99", "{:.2f}", " rad/s")
row("pel_min", "{:.3f}", " m")
row("pel_max", "{:.3f}", " m")
row("foot_max", "{:.3f}", " m")
print(f"  관절한계 초과(0.5도 초과분) {a['over_frac']*100:.1f}% · 최대 초과 {a['over_deg']:.4f}도"
      + (f"   (제로투 {b['over_frac']*100:.1f}%)" if b else ""))
if a["over_joints"]:
    print(f"    초과 관절: {', '.join(a['over_joints'][:6])}"
          + (" …" if len(a["over_joints"]) > 6 else ""))

bad = []
if a["nan"]:
    bad.append(f"NaN 이 {a['nan']}개 있다 — 자세 복원이 끊겼다")
if a["over_frac"] > 0.05:
    bad.append(f"관절 한계를 {a['over_frac']*100:.0f}% 프레임에서 "
               f"의미 있게(>0.5도, 최대 {a['over_deg']:.1f}도) 넘는다")
if a["pel_min"] < 0.40:
    bad.append(f"골반이 {a['pel_min']:.2f} m 까지 내려간다 — 앉거나 넘어지는 동작")
if a["pel_max"] > 1.20:
    bad.append(f"골반이 {a['pel_max']:.2f} m 까지 올라간다 — 점프로 보인다")
if a["qd_max"] > 40.0:
    bad.append(f"관절 속도 최대 {a['qd_max']:.0f} rad/s — G1 이 낼 수 없다")

warn = []
if not np.isnan(a["foot_max"]) and a["foot_max"] > 0.25:
    warn.append(f"발이 {a['foot_max']:.2f} m 까지 뜬다 — 공중 동작일 수 있다")
if b and a["qd_max"] > b["qd_max"] * 1.5:
    warn.append(f"관절 속도가 제로투의 {a['qd_max']/b['qd_max']:.1f}배다")

for w in warn:
    print(f"  ⚠ {w}")
if bad:
    print("  ❌ 학습으로 진행하지 않는다:")
    for x in bad:
        print(f"     - {x}")
    sys.exit(1)
print("  ✅ 통과 — 학습으로 진행한다")
sys.exit(0)
