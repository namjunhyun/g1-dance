#!/usr/bin/env bash
# BAD (영상 1 · 수정본 v6) → BeyondMimic 154차원 + 지연 랜덤화. 실기에서 성공한 제로투와 같은 action_rate(-0.1).
set -u
cd ~/whole_body_tracking && ~/bin/isaaclab_run.sh -p scripts/rsl_rl/train.py \
    --task=Tracking-Flat-G1-Wo-State-Estimation-Delay-v0 \
    --motion_file motions/bad_v6.npz --num_envs ${ENVS:-1024} --max_iterations ${ITERS:-10000} --headless \
    env.rewards.action_rate_l2.weight=-0.1
