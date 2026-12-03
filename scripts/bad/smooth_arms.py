"""팔 관절(어깨·팔꿈치·손목 14개)에 영위상 저역 필터. 각도는 unwrap 후 거른다. 사용법: python smooth_arms.py in.csv out.csv [차단Hz]"""
import sys, numpy as np
from scipy.signal import butter, filtfilt
C = np.loadtxt(sys.argv[1], delimiter=","); fc = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
b, a = butter(2, fc / 15.0)                       # 30 fps → 나이퀴스트 15 Hz
arm = list(range(7 + 15, 7 + 29))
C[:, arm] = filtfilt(b, a, np.unwrap(C[:, arm], axis=0), axis=0)
import mujoco as mj                                 # 필터가 한계를 살짝 넘길 수 있어 실제 가동 범위로 자른다
m = mj.MjModel.from_xml_path("/home/junhyun/unitree_g1_vibes/RL-shenanigans/unitree_mujoco/unitree_robots/g1/scene_29dof.xml")
lim = np.array([m.jnt_range[j] for j in range(1, m.njnt)])
C[:, 7:] = np.clip(C[:, 7:], lim[:, 0], lim[:, 1])
np.savetxt(sys.argv[2], C, delimiter=",", fmt="%.6f"); print(f"팔 {len(arm)}관절 {fc} Hz 저역 필터")
