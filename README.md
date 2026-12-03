# G1 Dance — Video → Humanoid Motion

Turning a single phone-camera dance video into whole-body dance on a **Unitree G1 (29-DoF)**:
human motion recovery → retargeting → tracking policy → sim2sim → real robot.

```
YouTube video ─► crop · un-mirror ─► GVHMR (human 3D motion) ─► GMR retarget (+ arm IK, ground fix, smoothing)
             ─► BeyondMimic tracking policy (Isaac Lab)  or  SONIC (pretrained controller)
             ─► MuJoCo sim2sim gate ─► real G1
```

| | Zero Two | BAD | REDRED |
|---|---|---|---|
| Status | ✅ Real robot | Sim (MuJoCo), real-robot runs via SONIC | Sim (SONIC) |
| Controller | BeyondMimic | BeyondMimic · SONIC | SONIC |

---

## 1. Zero Two — first real-robot dance

<p align="center">
<img src="media/zerotwo_gvhmr.gif" height="300"/>
<img src="media/zerotwo_sim2sim.gif" height="300"/>
<img src="media/zerotwo_real.gif" height="300"/>
</p>
<p align="center"><sub>① human 3D joints recovered by GVHMR (395 frames) · ② tracking policy in MuJoCo · ③ the same policy on the real G1 (with harness)</sub></p>

- Tracking policy trained in Isaac Lab (BeyondMimic), transferred to MuJoCo: body error **0.0570 m**.
  With the joint order wired wrong, the same policy falls immediately (0.7545 m) — Isaac Lab orders joints by tree BFS, so every joint is mapped **by name**.
- Missing pelvis twist was traced to GVHMR itself (monocular recovery has almost no torso-vertical rotation; retargeting kept 88%).
  Fixed by injecting counter-rotation against the pelvis: waist twist **12.9° → 45.8°**, foot contact unchanged.
- Passes all 7 MuJoCo robustness conditions (latency / motor-gain variations) — the reference the other dances are measured against.

---

## 2. BAD — retargeting a fast K-pop routine

Two cover videos were retargeted the same way and compared.

<p align="center"><img src="media/bad2_compare.gif" width="720"/></p>
<p align="center"><sub>Video 2 · original · GMR as-is · arm-fixed</sub></p>

**What went wrong:** GMR fits the arms' *twist* rotation — the least accurate quantity from video. Three right-shoulder joints stuck at their limit for 0.4 s, then flipped 92° in one frame.
**Fix:** keep legs/torso from GMR, re-solve only the four arm joints to match **elbow & wrist positions**, with real G1 limits, an anti-hyperextension bound, continuity, and a 3 Hz low-pass.

| Metric (video 2) | GMR as-is | Fixed |
|---|---|---|
| Upper-arm direction error (L / R) | 21.8° / 18.7° | 14.2° / 12.1° |
| Arm joint jumps (>20°/frame) | 119 | 31 |
| Large flips (>45°/frame) | 4 · max 92° | 0 · max 33° |
| Arm through torso (>1 cm) | 7.1% | 0.5% |
| Joint-limit violations | 0.0% | 0.0% |

<p align="center"><img src="media/bad1_compare.gif" width="720"/></p>
<p align="center"><sub>Video 1 · original · v5 · v6</sub></p>

<p align="center"><img src="media/seg3.png" width="720"/></p>
<p align="center"><sub>15–22 s, 1 s apart · top: original · middle: v4 · bottom: v5</sub></p>

<p align="center"><img src="media/wrist_zoom.png" width="600"/></p>
<p align="center"><sub>Wrist fix · top: v5 (wrist bent, pitch −92°) · bottom: v6 (wrist straight, palm orientation from wrist roll only)</sub></p>

Also handled: cropping the top 30% (overlaid group footage), un-mirroring, GVHMR height drift (up to 17–20 cm floating → lowest foot pinned to the floor), and a camera that made left/right look swapped.

### BAD on BeyondMimic — dancing in place

<p align="center"><img src="media/bad_bm_still.gif" width="600"/></p>
<p align="center"><sub>Fixed audience camera · red circle = start position</sub></p>

Removing the pelvis drift (a video-estimation error) from the reference and fine-tuning made the robot dance almost in place.

| Policy (MuJoCo) | 7-condition robustness | Max / final drift |
|---|---|---|
| Previous (soft 16500) | 4/7 | 78 / 75 cm |
| **Still 18500** | 4/7 | 38 / 5 cm |
| Zero Two (real-robot reference) | 7/7 | — |

The first 4 s are excluded: the side-on opening puts the reference center of mass 20–40 cm outside the stance foot, and three fixes all failed.

---

## 3. REDRED

<p align="center"><img src="media/redred_compare.gif" width="720"/></p>
<p align="center"><sub>v4 (16.4 s, with jump) · original (un-mirrored) · retargeted reference · SONIC physics sim</sub></p>

---

## 4. SONIC vs. BeyondMimic

**Chest bounce test (BAD 16.5–22.5 s).** A bounce was inserted on every beat (~123 BPM) and we measured how much SONIC actually reproduces.

<p align="center"><img src="media/sonic_chest.gif" width="720"/></p>
<p align="center"><sub>BAD v6 · waist 12° bounce · shoulder 10° bounce</sub></p>

SONIC follows waist **pitch** only **7–10%** (waist roll 94%, yaw 68%, shoulders 60–87%) — it keeps the torso upright for balance, so on SONIC the bounce can only be shown with the shoulders.

| MuJoCo | SONIC | BeyondMimic (BAD) |
|---|---|---|
| Joint tracking error | 9.8° | 7.1–7.9° |
| Waist bounce realized | 6–10% | 32–39% |
| Shoulder bounce realized | ~60% | 51–118% |
| Drift | 40–70 cm regardless of reference | follows the reference → fixable |

<p align="center"><img src="media/bad_drift.png" width="600"/></p>
<p align="center"><sub>SONIC sim pelvis path during BAD · v6 vs v7 (facing fixed, reference position pinned)</sub></p>

**Facing bug (from real-robot feedback):** the source video's first pose was 53° off camera, and SONIC aligns the first frame to the robot's heading, so the whole dance ran 53° skewed. v7 starts facing the camera and turns into the first pose over 2 s.

### SONIC ↔ BeyondMimic switcher

<p align="center"><img src="media/switcher.gif" width="480"/></p>
<p align="center"><sub>SONIC standing → switch ↓ → BeyondMimic BAD (38 s) → automatic return to SONIC → walking</sub></p>

`switcher.py` forwards exactly one of `rt/lowcmd_sonic` / `rt/lowcmd_bm` to `rt/lowcmd` — no damping in between.
Remote ↓ starts the dance (refused while walking); the dance ending returns to SONIC automatically; Select returns immediately.
Sim: 0 falls, 4.8 m walk after return, peak joint speed right after switching 2.4 / 3.6 rad/s (walking: 8 rad/s).

---

## Code

**Retargeting fixes** — [`scripts/bad/`](scripts/bad) (BAD order of application)

| Step | Script | What it does |
|---|---|---|
| 1 | GVHMR → GMR | human 3D motion from video, retargeted to G1 (`unitree_g1`) |
| 2 | `waist_bounce.py` | beat-synced waist bounce (slow ×1.5, fast ×2.5) |
| 3 | `arm_ik.py` · `arm_collide.py` | re-solve 4 arm joints to elbow/wrist **positions**, G1 limits, torso-penetration penalty, multi-start |
| 4 | `ground_fix.py` | remove GVHMR height drift — lowest foot on the floor |
| 5 | `smooth_arms.py` | 3 Hz low-pass on arm joints |
| 6 | `choreo_fix.py` | choreography details (16.5–22.5 s arm pose, wrist straight) |
| 7 | `shoulder_couple.py` | shoulder shrug coupling (×0.6) |
| 8 | `pad_standing.py` | standing pad before/after the dance |

Also: `render_retarget.py` (MuJoCo kinematic render), `gvhmr_overlay.py` (skeleton overlay), `podium_motion.py`, `waist_amp.py`, `train.sh`.

**REDRED & SONIC measurements** — [`scripts/redred/`](scripts/redred): `run_pipeline.sh`, `fix_arms.py`, `fix_balance.py`, `hop.py`, `chest_measure.py` (bounce realization), `sim_eval.sh`
**Motion sanity check** — [`scripts/para/check_motion.py`](scripts/para/check_motion.py)

Scripts are research code with absolute paths from the original machine — read before running.

**Real-robot deployment** → [g1-dance-deploy](https://github.com/namjunhyun/g1-dance-deploy): numpy-only 50 Hz policy runtime on the Jetson Orin NX, policy export, FK path check, runbook.

## Stack
GVHMR · GMR · BeyondMimic (whole_body_tracking) · SONIC · Isaac Lab · RSL-RL · MuJoCo · Unitree SDK2

## Credits
Source footage belongs to its creators and is shown here only as a research demonstration (no audio). If you are a creator and want it removed, please open an issue.

- **BAD** — ATEEZ. Cover videos: Video 1 by 젤리 ([YouTube Shorts](https://youtube.com/shorts/nSxOchbvl-w)), Video 2 by 나윤 ([YouTube Shorts](https://www.youtube.com/shorts/72XA31W9JSw))
- **REDRED** — CORTIS (BIGHIT MUSIC). Mirrored dance practice by 도다니dodani on YouTube: *코르티스(CORTIS) - REDRED #안무거울모드*
- **Zero Two** — only recovered skeletons and robot footage are shown.

Contact: [@namjunhyun](https://github.com/namjunhyun)
