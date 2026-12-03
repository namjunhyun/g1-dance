"""팔이 몸통·골반·다리를 뚫는 프레임 비율(침투 1 cm 초과). 사용법: python arm_collide.py motion.csv"""
import sys, numpy as np, mujoco as mj
XML="/home/junhyun/unitree_g1_vibes/RL-shenanigans/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
C=np.loadtxt(sys.argv[1],delimiter=','); m=mj.MjModel.from_xml_path(XML); d=mj.MjData(m)
name=lambda b: mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,b)
arm=lambda b: any(s in name(b) for s in ('shoulder','elbow','wrist','hand','rubber'))
body=lambda b: any(s in name(b) for s in ('torso','pelvis','waist','hip','knee','head','logo'))
G=[g for g in range(1,m.ngeom)]
pairs=[(a,b) for a in G for b in G if arm(m.geom_bodyid[a]) and body(m.geom_bodyid[b]) and m.geom_type[a]!=mj.mjtGeom.mjGEOM_MESH or False]
A=[g for g in G if arm(m.geom_bodyid[g])]; T=[g for g in G if body(m.geom_bodyid[g])]
hit=[]; worst=0
for r in C:
    d.qpos[:3]=r[:3]; d.qpos[3:7]=r[[6,3,4,5]]; d.qpos[7:]=r[7:]; mj.mj_kinematics(m,d)
    ft=np.zeros(6); pen=min(mj.mj_geomDistance(m,d,a,b,0.05,ft) for a in A for b in T)
    hit.append(pen<-0.01); worst=min(worst,pen)
hit=np.array(hit); t=np.where(hit)[0]/30
print(f"{sys.argv[1].split('/')[-1]:24s} 팔-몸통 침투 프레임 {100*hit.mean():.1f}% · 최대 {-100*worst:.1f} cm"+(f" · 구간 {t.min():.1f}~{t.max():.1f}s" if len(t) else ""))
