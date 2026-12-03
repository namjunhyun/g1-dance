"""GMR 리타게팅 CSV(루트 pos3·quat xyzw·관절 29 SDK 순서, 30 fps)를 MuJoCo 로 운동학 렌더하고 품질 지표를 낸다.

사용법: python render_retarget.py motion.csv out.mp4 metrics.json
지표
  joint_limit_frames  : 관절 한계를 0.02 rad 넘게 벗어난 프레임 비율
  max_joint_jump_deg  : 한 프레임(1/30 s) 사이 관절 최대 변화
  foot_slide_cm       : 발이 바닥 2 cm 안에 있을 때 프레임간 수평 이동 평균(접지 중 미끄러짐)
  foot_float_frames   : 두 발 모두 바닥에서 5 cm 넘게 뜬 프레임 비율
  penetration_cm      : 발의 최저점이 바닥 아래로 들어간 최대 깊이
"""
import json
import sys
import imageio
import mujoco as mj
import numpy as np

XML = "/home/junhyun/unitree_g1_vibes/RL-shenanigans/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
SDK = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
       "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
       "waist_yaw", "waist_roll", "waist_pitch",
       "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll",
       "left_wrist_pitch", "left_wrist_yaw",
       "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll",
       "right_wrist_pitch", "right_wrist_yaw"]
FPS = 30
src, out, mpath = sys.argv[1:4]
C = np.loadtxt(src, delimiter=",")
assert C.shape[1] == 36, C.shape
m = mj.MjModel.from_xml_path(XML); d = mj.MjData(m)
jid = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n + "_joint") for n in SDK]
qadr = np.array([m.jnt_qposadr[j] for j in jid])
lim = np.array([m.jnt_range[j] for j in jid])
feet = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
foot_geoms = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])] for b in feet]

m.vis.global_.offwidth, m.vis.global_.offheight = 720, 894
ren = mj.Renderer(m, 894, 720)
cam = mj.MjvCamera(); mj.mjv_defaultCamera(cam)
cam.distance, cam.elevation = 3.0, -8
# 정면에서 본다: 카메라 시선(azimuth) = 로봇 방향 + 180°. 방향은 2초 이동평균으로 펴서 따라간다
# (추출된 몸 방향이 서서히 돌아가는 드리프트가 있어도 앞모습을 유지하려고). 위치도 따라간다.
YAW = np.unwrap(np.arctan2(2 * (C[:, 6] * C[:, 5] + C[:, 3] * C[:, 4]), 1 - 2 * (C[:, 4] ** 2 + C[:, 5] ** 2)))
_k = np.ones(2 * FPS) / (2 * FPS)
YAW_S = np.convolve(np.pad(YAW, (FPS, FPS - 1), mode="edge"), _k, "valid")
XY_S = np.stack([np.convolve(np.pad(C[:, i], (FPS, FPS - 1), mode="edge"), _k, "valid") for i in (0, 1)], 1)
vw = imageio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=None)

fx, fz = [], []
for k, r in enumerate(C):
    d.qpos[:3] = r[:3]
    d.qpos[3:7] = r[[6, 3, 4, 5]]                                  # xyzw → wxyz
    d.qpos[qadr] = r[7:]
    mj.mj_forward(m, d)
    lows = []
    for gs in foot_geoms:                                          # 발 geom 의 최저점 z
        zs = []
        for g in gs:
            c, R, sz = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            zs.append(c[2] - (np.abs(R[2]) @ sz if m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX else sz[0]))
        lows.append(min(zs))
    fz.append(lows)
    fx.append([d.xpos[b][:2].copy() for b in feet])
    cam.azimuth = np.degrees(YAW_S[k]) + 180
    cam.lookat[:] = [XY_S[k, 0], XY_S[k, 1], 0.7]
    ren.update_scene(d, cam); vw.append_data(ren.render().copy())
vw.close()

fz = np.array(fz); fx = np.array(fx)                               # (N,2) , (N,2,2)
q = C[:, 7:]
viol = ((q < lim[:, 0] - 0.02) | (q > lim[:, 1] + 0.02))
dxy = np.linalg.norm(np.diff(fx, axis=0), axis=-1)                 # (N-1,2)
contact = (fz[1:] < 0.02) & (fz[:-1] < 0.02)
ground = fz.min()
met = {
    "frames": int(len(C)), "seconds": round(len(C) / FPS, 2),
    "joint_limit_frames_pct": round(100 * viol.any(1).mean(), 1),
    "joint_limit_worst": SDK[int(viol.sum(0).argmax())] if viol.any() else None,
    "max_joint_jump_deg": round(float(np.degrees(np.abs(np.diff(q, axis=0)).max())), 1),
    "jump_joint": SDK[int(np.abs(np.diff(q, axis=0)).max(0).argmax())],
    "foot_slide_cm": round(float(100 * dxy[contact].mean()), 2) if contact.any() else None,
    "foot_float_frames_pct": round(100 * float(((fz > 0.05).all(1)).mean()), 1),
    "penetration_cm": round(float(-100 * min(0.0, ground)), 1),
    "heading_drift_deg": round(float(np.degrees(YAW[-1] - YAW[0])), 1),
    "pelvis_travel_m": round(float(np.linalg.norm(C[-1, :2] - C[0, :2])), 2),
}
json.dump(met, open(mpath, "w"), ensure_ascii=False, indent=1)
print(json.dumps(met, ensure_ascii=False))
