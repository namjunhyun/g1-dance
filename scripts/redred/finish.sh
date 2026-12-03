#!/usr/bin/env bash
# 버전 마무리: <ver>/arms.csv → 균형 보정 → 렌더 → 서기 패딩 → npz → SONIC 등록(redred) → 시뮬 시험 → 비교 영상
# 사용법: finish.sh v2
set -euo pipefail
V=$1; R=~/redred; O=$R/out/$V; B=~/bad_pipeline
G="env -u PYTHONPATH $HOME/miniconda3/envs/gmr/bin/python"; D="env -u PYTHONPATH -u LD_LIBRARY_PATH $HOME/miniconda3/envs/g1deploy/bin/python"
$G $R/fix_balance.py $O/arms.csv $O/final.csv | tee $O/balance.txt
(cd $B && $G arm_collide.py $O/final.csv || true) | tee $O/collide.txt
(cd $B && $D render_retarget.py $O/final.csv $O/g1.mp4 $O/metrics.json > /dev/null)
(cd $B && $G pad_standing.py $O/final.csv $O/train.csv)
cp $O/train.csv ~/whole_body_tracking/motions_csv/redred_$V.csv
cd ~/whole_body_tracking && rm -f motions/redred_$V.npz
(~/bin/isaaclab_run.sh -p scripts/csv_to_npz.py --input_file motions_csv/redred_$V.csv --input_fps 30 --output_fps 50 --output_name redred_$V --headless > $R/logs/npz_$V.log 2>&1 &)
for i in $(seq 1 100); do [ -f motions/redred_$V.npz ] && break; sleep 5; done; sleep 4
pkill -f "output_name redred_$V" || true
cd /mnt/data/sonic/GR00T-WholeBodyControl/gear_sonic_deploy/reference
env -u PYTHONPATH ../../.venv_sim/bin/python - $V <<'EOF'
import numpy as np, pickle, sys
v = sys.argv[1]; m = np.load(f'/home/junhyun/whole_body_tracking/motions/redred_{v}.npz'); idx = np.array([0,4,10,18,5,11,19,9,16,22,28,17,23,29])
d = {'joint_pos': m['joint_pos'].astype(np.float32), 'joint_vel': m['joint_vel'].astype(np.float32)}
for k in ('body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w'): d[k] = m[k][:, idx].astype(np.float32)
d['_body_indexes'] = idx; d['time_step_total'] = len(m['joint_pos'])
pickle.dump({'redred': d}, open('/mnt/data/sonic/redred.pkl', 'wb')); print('npz', m['joint_pos'].shape)
EOF
rm -rf redred_tmp && env -u PYTHONPATH ../../.venv_sim/bin/python convert_motions.py /mnt/data/sonic/redred.pkl redred_tmp > /dev/null 2>&1
mkdir -p /mnt/data/sonic/motion_versions && rm -rf /mnt/data/sonic/motion_versions/redred_$V && cp -r redred_tmp/redred /mnt/data/sonic/motion_versions/redred_$V
rm -rf demo_motions/redred && mv redred_tmp/redred demo_motions/redred && rm -rf redred_tmp
cd /mnt/data/sonic && python3 auto_sim_test.py redred $R/sim/$V 5 | tee $R/sim/${V}_result.txt
$D /mnt/data/sonic/eval_tracking.py $R/sim/$V/qpos_judged.csv $O/train.csv | tee -a $R/sim/${V}_result.txt
S=$(grep -oP '재생 시작 \K[0-9.]+' $R/sim/${V}_result.txt)
S0=$(python3 -c "print($S + 59/30)")
$D /mnt/data/sonic/render_sim_qpos.py $R/sim/$V/qpos.csv $R/sim/$V/sim.mp4 $S0 $(python3 -c "print($S0+16.4)") > /dev/null
ffmpeg -loglevel error -y -t 16.4 -i $R/src/redred.mp4 -t 16.4 -i $O/g1.mp4 -i $R/sim/$V/sim.mp4 -filter_complex \
  "[0:v]fps=30,scale=540:600,setsar=1[a];[1:v]fps=30,scale=484:600,setsar=1[b];[2:v]fps=30,scale=484:600,setsar=1[c];[a][b][c]hstack=3,format=yuv420p[v]" \
  -map "[v]" -c:v libx264 -crf 27 -preset slow -movflags +faststart -an $R/artifact/redred_$V.mp4
ls -la $R/artifact/redred_$V.mp4
