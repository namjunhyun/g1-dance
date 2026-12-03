"""높이 드리프트 보정: 매 프레임 로봇 최저점-바닥 거리의 0.5 s 이동최솟값을 0.5 s 이동평균으로 펴서 루트 z 에서 뺀다.
0.5 s 보다 짧은 체공은 남는다. 사용법: python ground_fix.py in.csv out.csv"""
import sys, numpy as np, mujoco as mj
XML="/home/junhyun/unitree_g1_vibes/RL-shenanigans/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
SDK=["left_hip_pitch","left_hip_roll","left_hip_yaw","left_knee","left_ankle_pitch","left_ankle_roll","right_hip_pitch","right_hip_roll","right_hip_yaw","right_knee","right_ankle_pitch","right_ankle_roll","waist_yaw","waist_roll","waist_pitch","left_shoulder_pitch","left_shoulder_roll","left_shoulder_yaw","left_elbow","left_wrist_roll","left_wrist_pitch","left_wrist_yaw","right_shoulder_pitch","right_shoulder_roll","right_shoulder_yaw","right_elbow","right_wrist_roll","right_wrist_pitch","right_wrist_yaw"]
C=np.loadtxt(sys.argv[1],delimiter=','); m=mj.MjModel.from_xml_path(XML); d=mj.MjData(m)
qa=[m.jnt_qposadr[mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,n+"_joint")] for n in SDK]
geoms=[g for g in range(1,m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
gap=[]
for r in C:
    d.qpos[:3]=r[:3]; d.qpos[3:7]=r[[6,3,4,5]]; d.qpos[qa]=r[7:]; mj.mj_kinematics(m,d)
    ft=np.zeros(6); gap.append(min(mj.mj_geomDistance(m,d,0,g,2.0,ft) for g in geoms))
gap=np.array(gap); W=15
p=np.pad(gap,(W//2,W//2),mode='edge'); mn=np.array([p[i:i+W].min() for i in range(len(gap))])
p=np.pad(mn,(W//2,W//2),mode='edge'); off=np.convolve(p,np.ones(W)/W,'valid')
C[:,2]-=off; np.savetxt(sys.argv[2],C,delimiter=',',fmt='%.6f')
print("보정 전 최저점 높이 중앙 %.1f cm(최대 %.1f) · 보정량 %.1f~%.1f cm"%(np.median(gap)*100,gap.max()*100,off.min()*100,off.max()*100))
