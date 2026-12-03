#!/usr/bin/env bash
# REDRED: GVHMR 결과(pt) → GMR → 팔 IK → 바닥 보정 → 팔 필터 → 렌더(지표) → 서기 패딩
# 사용법: run_pipeline.sh <gvhmr 출력 폴더 이름> <태그>
set -euo pipefail
NAME=$1; TAG=$2
R=~/redred; B=~/bad_pipeline; O=$R/out/$TAG; mkdir -p $O
G="env -u PYTHONPATH -u AMENT_PREFIX_PATH -u COLCON_PREFIX_PATH $HOME/miniconda3/envs/gmr/bin/python"
PT=~/GVHMR/outputs/demo/$NAME/hmr4d_results.pt
cd ~/GMR
$G scripts/gvhmr_to_robot.py --gvhmr_pred_file $PT --robot unitree_g1 --save_path $O/g1.pkl > $O/gmr.log 2>&1
# 사람 관절 위치 (SMPL 22 관절) — arm_ik 의 목표 방향
$G - "$PT" "$O/human.npy" <<'EOF'
import sys, numpy as np, pathlib
from general_motion_retargeting.utils.smpl import load_gvhmr_pred_file
_, _, out, _ = load_gvhmr_pred_file(sys.argv[1], pathlib.Path("assets/body_models"))
J = out.joints.detach().numpy().squeeze()[:, :22]; np.save(sys.argv[2], J); print("human", J.shape)
EOF
cd $B
$G arm_ik.py $O/human.npy $O/g1.pkl $O/armik.csv
$G ground_fix.py $O/armik.csv $O/ground.csv
$G smooth_arms.py $O/ground.csv $O/final.csv 3
$G arm_collide.py $O/final.csv || true
env -u PYTHONPATH -u LD_LIBRARY_PATH ~/miniconda3/envs/g1deploy/bin/python render_retarget.py $O/final.csv $O/g1.mp4 $O/metrics.json > /dev/null
$G pad_standing.py $O/final.csv $O/train.csv
cat $O/metrics.json
