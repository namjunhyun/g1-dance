"""허리 바운스: 허리 3관절을 느린 성분(0.5 Hz 이하)과 빠른 성분으로 나눠, 느린 건 g_slow 배, 빠른 건 g_fast 배로 키운다.
기준 허리 = GMR 원본(base.pkl). 결과는 in.csv 의 허리 열만 바꿔 out.csv 로. 한계 근처는 tanh 로 부드럽게 눌러 넣는다.
사용법: python waist_bounce.py base.pkl in.csv out.csv [g_slow g_fast]"""
import pickle, sys, numpy as np, mujoco as mj
from scipy.signal import butter, filtfilt
base = pickle.load(open(sys.argv[1], "rb"))["dof_pos"]; C = np.loadtxt(sys.argv[2], delimiter=",")
gs, gf = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (1.5, 2.5)
m = mj.MjModel.from_xml_path("/home/junhyun/unitree_g1_vibes/RL-shenanigans/unitree_mujoco/unitree_robots/g1/scene_29dof.xml")
W = [12, 13, 14]; lim = np.array([m.jnt_range[1 + j] for j in W])
w = base[:len(C), W]; b, a = butter(2, 0.5 / 15.0); slow = filtfilt(b, a, w, axis=0); fast = w - slow
mean = w.mean(0); x = mean + gs * (slow - mean) + gf * fast
c = (lim[:, 0] + lim[:, 1]) / 2; h = 0.95 * (lim[:, 1] - lim[:, 0]) / 2
C[:, 7 + 12:7 + 15] = c + h * np.tanh((x - c) / h)
np.savetxt(sys.argv[3], C, delimiter=",", fmt="%.6f")
nf = C[:, 7 + 12:7 + 15] - filtfilt(b, a, C[:, 7 + 12:7 + 15], axis=0)
print(f"허리 느린 {gs}배·빠른 {gf}배 · 빠른 성분(바운스) 표준편차(°) yaw/roll/pitch: 원본 {np.degrees(fast.std(0)).round(1)} → {np.degrees(nf.std(0)).round(1)}")
