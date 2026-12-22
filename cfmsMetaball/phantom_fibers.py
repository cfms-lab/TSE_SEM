"""가상 섬유 매트 팬텀 생성기 — 알고리즘 정확도 검증용 (정답을 완전히 아는 시료).

통제 변수 하나를 단계적으로 바꾼
이미지 시리즈를 만들고, 정답(섬유별 중심선·반지름·깊이·가시율)을 CSV로 함께 저장한다.

생성 모델 (실측 SEM의 관찰을 그대로 역방향으로 사용):
  - 섬유 = 2차 Bézier 관(직선~완곡), 반지름 r, 깊이 z ∈ [0,1]
  - painter's algorithm: 깊은(어두운) 것부터 그린다 → 겹침에서 자연스러운 occlusion
  - 밝기 = z에 선형 (관찰 8: 위층일수록 밝다), 배경 40, 블러 1px + 가우시안 노이즈
  - 섬유별 가시율(위층에 가려지지 않은 비율)을 label map에서 계산해 정답에 기록
"""
import os
import csv
import numpy as np
import cv2

PI = np.pi


def _bezier2(P0, P1, P2, n):
	t = np.linspace(0.0, 1.0, n)[:, None]
	return (1 - t) ** 2 * P0 + 2 * (1 - t) * t * P1 + t ** 2 * P2


def make_mat(size=256, n_fibers=12, kappa=0.0, mean_angle_deg=45.0,
			 r_range=(3.0, 8.0), n_layers=3, sag=0.15, seed=0,
			 bg=40.0, b_lo=95.0, b_hi=200.0, noise=4.0, info_bar=0):
	"""팬텀 한 장 생성 → (img uint8, gt 리스트).

	kappa      : 배향 von Mises 집중도. 0이면 등방(uniform), 클수록 mean_angle로 몰림.
	n_layers   : 깊이 z를 이 개수의 층으로 양자화. 밝기 = z 선형.
	sag        : 곡률 — 현 길이 대비 제어점 이탈 비율(0=직선).
	가시율은 렌더 후 label map으로 실측한다.
	"""
	rng = np.random.default_rng(seed)
	J = I = int(size)
	D = float(size)
	gt = []
	for fid in range(n_fibers):
		if kappa <= 0:
			th = rng.uniform(0, PI)
		else:														# 축(axial) von Mises: 2θ 표본
			th = (np.radians(mean_angle_deg) + 0.5 * rng.vonmises(0.0, kappa)) % PI
		d = np.array([np.cos(th), np.sin(th)])
		nv = np.array([-d[1], d[0]])
		c = rng.uniform(0.15 * D, 0.85 * D, size=2)
		L = rng.uniform(0.8 * D, 1.6 * D)
		P0 = c - 0.5 * L * d
		P2 = c + 0.5 * L * d
		P1 = c + rng.uniform(-sag, sag) * L * nv					# 곡률
		r = float(rng.uniform(*r_range))
		layer = int(rng.integers(0, n_layers))
		z = layer / max(n_layers - 1, 1) if n_layers > 1 else 1.0
		bright = b_lo + (b_hi - b_lo) * z
		gt.append(dict(id=fid, P0=P0, P1=P1, P2=P2, r=r, z=z, layer=layer,
					   bright=bright, angle_deg=float(np.degrees(th) % 180.0)))

	canvas = np.full((J, I), bg, np.float32)
	label = np.full((J, I), -1, np.int32)
	masks = []
	for f in sorted(gt, key=lambda f: f["z"]):						# painter: 깊은 것부터
		pts = _bezier2(f["P0"], f["P1"], f["P2"], 160)
		mask = np.zeros((J, I), np.uint8)
		pl = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
		cv2.polylines(mask, [pl], False, 1, thickness=max(int(round(2 * f["r"])), 2))
		canvas[mask > 0] = f["bright"]
		label[mask > 0] = f["id"]
		masks.append((f["id"], mask))

	for fid, mask in masks:											# 가시율 실측
		tot = int((mask > 0).sum())
		vis = int(((mask > 0) & (label == fid)).sum())
		for f in gt:
			if f["id"] == fid:
				f["visible_frac"] = vis / max(tot, 1)
				pts = _bezier2(f["P0"], f["P1"], f["P2"], 160)
				seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
				inb = ((pts[:, 0] >= 0) & (pts[:, 0] < I) &
					   (pts[:, 1] >= 0) & (pts[:, 1] < J))
				f["length"] = float(seg[inb[:-1]].sum())			# 화면 안 길이
				break

	canvas = cv2.GaussianBlur(canvas, (0, 0), 1.0)
	canvas += rng.normal(0.0, noise, size=canvas.shape)
	if info_bar > 0:												# SEM 정보바 흉내
		canvas[J - info_bar:, :] = 8.0
	img = np.uint8(np.clip(canvas, 0, 255))
	return img, gt


def save_phantom(path_png, img, gt):
	cv2.imwrite(path_png, img)
	with open(os.path.splitext(path_png)[0] + "_gt.csv", "w", newline="") as fp:
		w = csv.writer(fp)
		w.writerow(["id", "P0x", "P0y", "P1x", "P1y", "P2x", "P2y",
					"r", "z", "layer", "bright", "angle_deg", "length", "visible_frac"])
		for f in gt:
			w.writerow([f["id"],
						round(float(f["P0"][0]), 1), round(float(f["P0"][1]), 1),
						round(float(f["P1"][0]), 1), round(float(f["P1"][1]), 1),
						round(float(f["P2"][0]), 1), round(float(f["P2"][1]), 1),
						round(f["r"], 2), round(f["z"], 3), f["layer"],
						round(f["bright"], 1), round(f["angle_deg"], 1),
						round(f.get("length", 0.0), 1), round(f.get("visible_frac", 1.0), 3)])


def make_series(out_dir, size=256):
	"""4개 시리즈 — 파일명에 통제 변수와 값이 박힌다."""
	os.makedirs(out_dir, exist_ok=True)
	made = []
	# A) 개수(밀도): 검출률이 밀도에 어떻게 무너지는가
	for n in (6, 12, 24):
		img, gt = make_mat(size, n_fibers=n, kappa=0, n_layers=3, seed=100 + n)
		p = os.path.join(out_dir, f"phA_count{n:02d}.png")
		save_phantom(p, img, gt)
		made.append(p)
	# B) 배향 이방성: 전역 PCA/배향 분포가 κ를 복원하는가
	for kp in (0, 4, 16):
		img, gt = make_mat(size, n_fibers=16, kappa=kp, mean_angle_deg=45.0,
						   n_layers=3, seed=200 + kp)
		p = os.path.join(out_dir, f"phB_kappa{kp:02d}.png")
		save_phantom(p, img, gt)
		made.append(p)
	# C) 층수: 깊이 순위·가림 복원
	for nl in (1, 3, 5):
		img, gt = make_mat(size, n_fibers=15, kappa=0, n_layers=nl, seed=300 + nl)
		p = os.path.join(out_dir, f"phC_layers{nl}.png")
		save_phantom(p, img, gt)
		made.append(p)
	# D) 반지름: 반지름 추정 정확도
	for r in (3, 6, 10):
		img, gt = make_mat(size, n_fibers=10, kappa=0, r_range=(r, r),
						   n_layers=3, seed=400 + r)
		p = os.path.join(out_dir, f"phD_radius{r:02d}.png")
		save_phantom(p, img, gt)
		made.append(p)
	return made
