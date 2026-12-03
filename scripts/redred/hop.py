"""SONIC 시뮬 qpos 에서 한 발 구간 동안 딛는 왼발이 뜨는 정도. 사용법: python hop.py 버전 재생시작초"""
import sys, numpy as np, mujoco as mj
v, s0 = sys.argv[1], float(sys.argv[2])
m = mj.MjModel.from_xml_path('/mnt/data/sonic/GR00T-WholeBodyControl/gear_sonic/data/robot_model/model_data/g1/scene_nohand.xml'); d = mj.MjData(m)
F = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, f'{s}_ankle_roll_link') for s in ('left', 'right')]
Q = np.loadtxt(f'/home/junhyun/redred/sim/{v}/qpos.csv', delimiter=','); st = s0 + 59 / 30
for a, b in ((4.5, 6.5), (12.5, 14.3)):
    z = []
    for r in Q[(Q[:, 0] >= st + a) & (Q[:, 0] <= st + b)]:
        d.qpos[:] = r[1:1 + m.nq]; mj.mj_kinematics(m, d); z.append([d.xpos[f][2] for f in F])
    z = np.array(z); print(f'{v} {a}~{b}s 딛는 왼발 최고 {z[:,0].max()*100:.1f}cm · 8cm 넘게 뜬 비율 {(z[:,0]>0.08).mean()*100:.0f}% · 오른발 최고 {z[:,1].max()*100:.0f}cm')
