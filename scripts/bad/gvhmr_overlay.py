# GVHMR 이 뽑은 사람 자세(SMPL-X 관절)를 원본 프레임 위에 그려, 추출 단계에서 이미 팔이 틀렸는지 본다.
# 사용법: (GVHMR 루트에서) python gvhmr_overlay.py <results.pt> <video.mp4> <out.png> t1 t2 ...
import sys, cv2, torch, numpy as np
sys.path.insert(0, ".")
from hmr4d.utils.smplx_utils import make_smplx
res, vid, out, ts = sys.argv[1], sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4:]]
pred = torch.load(res, map_location="cpu")
sm = make_smplx("supermotion")
p = {k: v for k, v in pred["smpl_params_incam"].items()}
J = sm(**p).joints[:, :22].detach().numpy()          # (F,22,3) 카메라 좌표
K = pred["K_fullimg"][0].numpy()
BONES = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (9, 13), (9, 14),
         (13, 16), (16, 18), (18, 20), (14, 17), (17, 19), (19, 21),   # 팔: 13/16/18/20 왼, 14/17/19/21 오른
         (0, 1), (1, 4), (4, 7), (0, 2), (2, 5), (5, 8)]
cap = cv2.VideoCapture(vid); fps = cap.get(cv2.CAP_PROP_FPS); tiles = []
for t in ts:
    f = int(round(t * fps)); cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
    uv = (K @ J[f].T).T; uv = uv[:, :2] / uv[:, 2:]
    for a, b in BONES:
        col = (0, 0, 255) if a in (13, 16, 18) or b in (16, 18, 20) else (255, 120, 0) if a in (14, 17, 19) or b in (17, 19, 21) else (0, 220, 0)
        cv2.line(img, tuple(int(x) for x in uv[a]), tuple(int(x) for x in uv[b]), col, 6)
    cv2.putText(img, f"{t:.2f}s", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 5)
    tiles.append(cv2.resize(img, (360, int(img.shape[0] * 360 / img.shape[1]))))
cv2.imwrite(out, np.hstack(tiles)); print("빨강=SMPL 왼팔, 파랑=SMPL 오른팔")
