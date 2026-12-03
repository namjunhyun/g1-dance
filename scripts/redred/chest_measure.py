"""BAD 가슴 꿀렁 구간(16.5~22.5 s)의 허리 pitch 빠른 성분: 참조 vs SONIC 시뮬. 사용법: python chest_measure.py ref.csv qpos.csv 재생시작"""
import sys, numpy as np, mujoco as mj
from scipy.signal import butter, filtfilt
m = mj.MjModel.from_xml_path('/mnt/data/sonic/GR00T-WholeBodyControl/gear_sonic/data/robot_model/model_data/g1/scene_nohand.xml'); d = mj.MjData(m)
nm = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
wp = m.jnt_qposadr[nm.index('waist_pitch_joint')]
head = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'torso_link')
C = np.loadtxt(sys.argv[1], delimiter=','); Q = np.loadtxt(sys.argv[2], delimiter=','); s0 = float(sys.argv[3])
b, a = butter(2, 1.0 / 15); hf = lambda x: x - filtfilt(b, a, x)
tr = np.arange(len(C)) / 30; ref = np.degrees(C[:, 7 + 14]); sim = np.degrees(np.interp(tr + s0, Q[:, 0], Q[:, 1 + wp]))
seg = (tr >= 59 / 30 + 16.5) & (tr <= 59 / 30 + 22.5)
# 시뮬에서 몸통(torso) 월드 pitch 빠른 성분 = 보이는 꿀렁
tp = []
for t in tr:
    i = np.argmin(np.abs(Q[:, 0] - (t + s0))); d.qpos[:] = Q[i, 1:1 + m.nq]; mj.mj_kinematics(m, d)
    R = d.xmat[head].reshape(3, 3); tp.append(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
tp = np.array(tp)
for jn, col in (("left_shoulder_pitch", 15), ("right_shoulder_pitch", 22)):
    ja = m.jnt_qposadr[nm.index(jn + "_joint")]; rr = np.degrees(C[:, 7 + col]); ss = np.degrees(np.interp(tr + s0, Q[:, 0], Q[:, 1 + ja]))
    print(f"{jn} 빠른성분: 참조 {hf(rr)[seg].std():.1f}° · 시뮬 {hf(ss)[seg].std():.1f}°")
print(f"허리 pitch 빠른성분 표준편차: 참조 {hf(ref)[seg].std():.1f}° · 시뮬 {hf(sim)[seg].std():.1f}° (실현 {100*hf(sim)[seg].std()/hf(ref)[seg].std():.0f}%) · 시뮬 몸통 월드 pitch 빠른성분 {hf(tp)[seg].std():.1f}°")
