"""허리 '꿀렁임' 키우기: GMR 허리 3관절(yaw·roll·pitch)의 평균 대비 움직임을 gain 배로 키운다.
한계 근처에서 딱 막히지 않게 tanh 로 부드럽게 눌러 넣는다(가동 범위의 95% 안).
사용법: python waist_amp.py in.pkl out.pkl [gain]"""
import pickle, sys, numpy as np, mujoco as mj
d = pickle.load(open(sys.argv[1], "rb")); g = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
m = mj.MjModel.from_xml_path("/home/junhyun/unitree_g1_vibes/RL-shenanigans/unitree_mujoco/unitree_robots/g1/scene_29dof.xml")
W = [12, 13, 14]
lim = np.array([m.jnt_range[1 + j] for j in W])
q = d["dof_pos"].copy(); w = q[:, W]
c = (lim[:, 0] + lim[:, 1]) / 2; h = 0.95 * (lim[:, 1] - lim[:, 0]) / 2
mean = w.mean(0); x = mean + g * (w - mean)
q[:, W] = c + h * np.tanh((x - c) / h)
d["dof_pos"] = q; pickle.dump(d, open(sys.argv[2], "wb"))
print(f"허리 {g}배 · 표준편차(°) 전 {np.degrees(w.std(0)).round(1)} → 후 {np.degrees(q[:, W].std(0)).round(1)}")
