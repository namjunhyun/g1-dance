#!/usr/bin/env bash
# 저장된 SONIC 모션 버전을 N 번 시뮬 시험: sim_eval.sh <버전> [N]
V=$1; N=${2:-3}; R=~/redred; REF=/mnt/data/sonic/GR00T-WholeBodyControl/gear_sonic_deploy/reference/demo_motions
rm -rf $REF/redred && cp -r /mnt/data/sonic/motion_versions/redred_$V $REF/redred
for i in $(seq 1 $N); do
  O=$R/sim/${V}_r$i; for _try in 1 2 3; do python3 /mnt/data/sonic/auto_sim_test.py redred $O 5 > $O.txt 2>&1; [ $? -ne 3 ] && break; echo "  (춤 전 넘어짐 → 다시)"; done
  S=$(env -u PYTHONPATH $HOME/miniconda3/envs/g1deploy/bin/python /mnt/data/sonic/eval_tracking.py $O/qpos_judged.csv $R/out/$V/train.csv | tee -a $O.txt | grep -oP '재생 시작 \K[0-9.]+')
  echo "[$V #$i] $(grep -E '넘어짐' $O.txt | grep -oP '시뮬 초기화.*') · $(grep -oP '관절오차 평균 [0-9.]+°' $O.txt)"
  [ -n "$S" ] && (cd $R && env -u PYTHONPATH $HOME/miniconda3/envs/g1deploy/bin/python hop.py ${V}_r$i $S | sed -n 1p)
done
