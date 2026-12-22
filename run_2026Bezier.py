"""3D Hough((x,y,θ) 리프팅) + cubic Bézier 관 재구성 실행기.

2010/2026 버전과 같은 이미지·같은 저장 규약을 쓰되, 파이프라인을 새로 짠 세 번째 방법이다.
  - 문제 (3) 겹침이 굵어짐 : 반지름을 '방향별' 스케일-공간에서 재므로 blob 내접원으로 부풀지 않는다.
  - 문제 (4)(5) occlusion : (x,y,θ) 공간에서 곡률 한계 내 도약으로 가려진 하층 구간을 복원한다.
  - 문제 (6) 과분절       : 교차점을 '통과'하며 추적하므로 한 섬유가 한(또는 몇) 개의 Bézier로 남는다.

사용:
  uv run python run_2026Bezier.py                 # 트랙바 + polyscope 대화형
  uv run python run_2026Bezier.py --batch         # GUI 없이 1회 처리·저장·통계 출력
  uv run python run_2026Bezier.py --batch <SEM 영상 경로>
"""
import os
import sys
import numpy as np
import cv2 as cv

from cfmsMetaball._1_cvPrestep import _1_CVPre
from cfmsMetaball._6_statistics import _6_Stats
from cfmsMetaball._8_bezier3d import _8_Bezier3D

BATCH = "--batch" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]

# 처리할 이미지
fname             = 'pics/phantoms/phA_count12.png'

if args:
    fname = args[0]

home_dir          = os.path.join("outputs",
                                 os.path.splitext(os.path.basename(fname))[0] + "_bezier") + os.sep
WIN_CAPTION       = 'Bezier3D ' + os.path.basename(fname)
# SEM 스케일바로부터 픽셀→나노미터 환산계수. 2010년 논문은 1um=84px → 1000/84≈11.9. None이면 픽셀 단위.
NM_PER_PX         = None
# 능선/응답 계산에서 제외할 SEM 정보바(스케일바·텍스트) 높이[px]. 0이면 끔.
CROP_BOTTOM       = 0 if "phantoms" in fname else 28
# (x,y,θ) 누산기의 방향 해상도. 18이면 10° 간격.
N_THETA           = 18
# 방향별 스케일-공간에 쓸 σ 목록. 반지름 R ≈ 0.78·σ 이므로 최대 σ가 가장 굵은 섬유의 R/0.78보다
# 커야 한다(그러지 않으면 굵은 쪽이 최대 σ에서 포화되어 과소평가된다).
# 06_256처럼 배율이 높아 R≈10~15px인 이미지는 σ_max≈20이 필요하고, 배율이 낮으면 줄여서 빠르게.
# σ=27은 06_256의 최굵은 섬유(201nm, R≈17px 이상)가 σ=21에서 포화되는 것을 실측하고 추가했다.
SCALES            = (1.2, 1.8, 2.6, 3.8, 5.5, 8.0, 11.5, 16.0, 21.0, 27.0)
# 필터의 섬유방향 신장률. 크면 교차 분리가 좋아지지만 급한 곡률에 둔해진다.
ELONG             = 2.5
TRACKBARS_READY   = False
os.makedirs(home_dir, exist_ok=True)

_PS = None
if not BATCH:
    import polyscope
    _PS = polyscope
    _PS.init()
    _PS.set_up_dir("neg_x_up")
    _PS.set_front_dir("z_front")
    _PS.set_screenshot_extension(".png")


def Process(img0, thres_min, thres_max, sensitivity, gap_max, max_seg, min_len):
    # 1) 전처리 — 2026 버전과 동일. hist(평활화 gray)만 리프팅에 쓰고, thres는 기공 통계용.
    CVPRE   = _1_CVPre(img0, thres_min, thres_max)

    # 2) 3D Hough 리프팅 → 교차 보존 추적 → cubic Bézier 관 → over/under 층 z
    BZ      = _8_Bezier3D(CVPRE, n_theta=N_THETA, scales=SCALES, elong=ELONG,
                          sensitivity=sensitivity, gap_max=gap_max, max_seg=max_seg,
                          min_len=min_len, nm_per_px=NM_PER_PX, crop_bottom=CROP_BOTTOM)

    # 3) 통계 — Bézier 고유 통계(BZ)와, 2010/2026과 비교 가능한 metaball 통계(_6_Stats) 둘 다.
    MB      = BZ.as_mballs()
    STATS   = _6_Stats(CVPRE, MB, nm_per_px=NM_PER_PX)

    for s in (CVPRE, BZ, STATS):
        s.save(home_dir)
    print(BZ)
    print(STATS)

    if _PS is not None:
        BZ.add_to(_PS)

    row0    = my_hstack((CVPRE.gray,      BZ.orient_bgr,  BZ.support_bgr))
    row1    = my_hstack((BZ.bezier_bgr,   BZ.synth_bgr,   BZ.rad_bgr))
    return np.vstack([row0, row1])


def on_trackbar(val):
    if not TRACKBARS_READY:
        return
    thres_max   = max(cv.getTrackbarPos('Thres_max',   WIN_CAPTION), 1)
    thres_min   = max(cv.getTrackbarPos('Thres_min',   WIN_CAPTION), 1)
    sensitivity = max(cv.getTrackbarPos('Sensitivity', WIN_CAPTION), 1) / 100.0   # 낮추면 더 많이 검출
    gap_max     = float(max(cv.getTrackbarPos('OcclJump',    WIN_CAPTION), 2))    # 가림 도약 최대 거리[px]
    max_seg     = max(cv.getTrackbarPos('MaxBezSeg',   WIN_CAPTION), 1)           # 1이면 섬유=cubic 1개
    min_len     = float(max(cv.getTrackbarPos('MinLen',      WIN_CAPTION), 4))
    all_images  = Process(img0, thres_min, thres_max, sensitivity, gap_max, max_seg, min_len)
    cv.imshow(WIN_CAPTION, all_images)


def my_hstack(img_list):   # 출력 시에만 gray를 BGR로 바꾸고 가로로 나열한다.
    new_row = [cv.cvtColor(img.copy(), cv.COLOR_GRAY2BGR) if img.ndim <= 2 else img.copy()
               for img in img_list]
    return np.hstack(new_row)


img0 = cv.imread(fname)
if img0 is None:
    raise SystemExit(f"이미지를 열 수 없습니다: {fname}")

if BATCH:
    imgs = Process(img0, 75, 255, 1.0, 16.0, 4, 14.0)
    cv.imwrite(home_dir + "run_2026Bezier_mosaic.png", imgs)
    print("saved →", home_dir)
else:
    cv.namedWindow(WIN_CAPTION)
    cv.createTrackbar('Thres_max',   WIN_CAPTION, 255, 255, on_trackbar)
    cv.createTrackbar('Thres_min',   WIN_CAPTION,  75, 255, on_trackbar)
    cv.createTrackbar('Sensitivity', WIN_CAPTION, 100, 300, on_trackbar)   # /100 배율
    cv.createTrackbar('OcclJump',    WIN_CAPTION,  16,  48, on_trackbar)
    cv.createTrackbar('MaxBezSeg',   WIN_CAPTION,   4,   8, on_trackbar)
    cv.createTrackbar('MinLen',      WIN_CAPTION,  14, 100, on_trackbar)
    TRACKBARS_READY = True
    on_trackbar(0)
    _PS.show()
    cv.waitKey(0)
    cv.destroyAllWindows()
