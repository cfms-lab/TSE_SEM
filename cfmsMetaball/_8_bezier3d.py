"""3D Hough(=(x,y,θ) 리프팅) + cubic Bézier 관(tube) 재구성.

2026 버전의 남은 두 문제를 정면으로 겨냥한다.
  (4)(5) occlusion : 위 섬유에 가려진 아래 섬유가 복원되지 않는다.
  (6)    분절       : 한 섬유가 수십 조각으로 끊겨 배향 통계가 망가진다.

■ 왜 '3D' Hough인가 — 그리고 왜 10차원이 아닌가
  섬유를 cubic Bézier로 두면 제어점 8 DOF + 선형 반지름 2 DOF = 10차원 파라미터 공간이다.
  Hough 누산기는 4~5차원을 넘으면 차원의 저주로 계산·메모리가 붕괴한다(point cloud 실린더
  검출에서 5D Hough를 저차원 2단계로 쪼개는 것이 표준 해법이다). 그래서 여기서는 파라미터
  공간을 분해한다.

    A) 3D 누산기 (x, y, θ)  ← 실제로 투표하는 공간. 방향(orientation) 리프팅.
       각 픽셀·각 방향마다 '그 방향으로 누운 섬유가 여기 있는가'를 점수로 갖는다.
       교차점에서 두 섬유는 서로 다른 θ 슬라이스로 분리되므로 겹침이 풀린다(2-1: 굵어짐 방지).
       스케일(반지름)은 각 (x,y,θ)에서 응답 최대 σ로 국소 결정 → 4번째 축을 누산기에서 제거.

    B) 리프팅 공간에서의 추적(tracing)
       θ 슬라이스를 따라가므로 '다른 섬유를 통과'해도 궤적이 끊기지 않고(6번 문제),
       가려져 응답이 사라진 구간은 곡률 한계 내에서 뛰어넘어 잇는다(4·5번 문제 = 하층 복원).

    C) cubic Bézier 피팅 — Bézier는 제어점에 대해 '선형'이므로 최소제곱 해가 닫힌 형태로 나온다.
       투표를 10차원에서 하는 대신, 3D에서 얻은 궤적에 곡선을 맞추고 리프팅 공간에서 재검증한다.
       반지름은 가정대로 호길이에 대한 1차 함수 r(s) = r0(1-s) + r1·s.

    D) over/under 판정 → 층 z. 교차점에서 응답이 연속인 쪽이 위, 끊긴 쪽이 아래.
       그 z로 3D 층 구조를 만들고, 아래층부터 그려 원본 SEM을 재합성(검증 이미지)한다.

■ 좌표 규약 (기존 모듈과 동일하게 유지)
  이미지 좌표는 (x, y) = (col, row), y는 아래로 증가. 각도 θ = atan2(dy, dx)로 _6_statistics의
  _principal_angle_deg와 같은 관례. metaball의 MBall은 X=row, Y=col.
"""
import os
import csv
import hashlib
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .metafiber import MFiber, MBall

PI = np.pi


# ------------------------------------------------------------------ 기본 유틸
def _g1d(sigma, order=0):
	"""1차원 Gaussian 커널(order=0) 또는 그 2차 미분(order=2)."""
	m = max(int(np.ceil(4.0 * sigma)), 1)
	x = np.arange(-m, m + 1, dtype=np.float64)
	g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
	g /= g.sum()
	if order == 0:
		return g.astype(np.float32)
	h = (x ** 2 / sigma ** 2 - 1.0) / (sigma ** 2) * g
	h -= h.mean()					# DC 성분 제거 → 평탄한 밝기에 반응하지 않게
	return h.astype(np.float32)


def _pad_square(img):
	"""회전해도 잘리지 않도록 대각선 길이의 정사각형으로 패딩."""
	J, I = img.shape[:2]
	D = int(np.ceil(np.hypot(J, I))) + 4
	top = (D - J) // 2
	left = (D - I) // 2
	out = cv2.copyMakeBorder(img, top, D - J - top, left, D - I - left, cv2.BORDER_REPLICATE)
	return out, (top, left)


def _rot(img, deg):
	"""중심 기준 회전. _rot(img, degrees(θ))는 방향 θ인 섬유를 '수평'으로 만든다.

	getRotationMatrix2D의 전방 사상은 (x,y)→(x cos a + y sin a, -x sin a + y cos a)이므로
	방향벡터 (cosθ, sinθ)는 (cos(θ-a), sin(θ-a))로 간다. a=θ면 수평이 된다.
	"""
	h, w = img.shape[:2]
	M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), deg, 1.0)
	return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _norm8(x):
	x = np.asarray(x, np.float32)
	lo = float(x.min())
	rng = float(x.max()) - lo
	return np.uint8((x - lo) * (255.0 / rng)) if rng > 0 else np.zeros(x.shape, np.uint8)


def _otsu_float(x):
	"""양수 float 맵의 Otsu 임계값을 원래 스케일로 되돌려 반환."""
	m = float(x.max())
	if m <= 0:
		return 0.0
	x8 = np.uint8(np.clip(x / m, 0, 1) * 255)
	t8 = cv2.threshold(x8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
	return float(t8) / 255.0 * m


def _median_along(v, k=5):
	"""1차원 배열에 폭 2k+1 중앙값 필터. 스파이크형 이상치 제거용."""
	n = len(v)
	if n <= 2:
		return np.asarray(v, float).copy()
	pad = np.pad(np.asarray(v, float), k, mode="edge")
	win = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1)
	return np.median(win, axis=1)


def _bilinear(im, x, y):
	"""(x=col, y=row) 실수 좌표에서 이중선형 샘플링."""
	J, I = im.shape
	x = np.clip(x, 0, I - 1.001)
	y = np.clip(y, 0, J - 1.001)
	x0 = np.floor(x).astype(np.int32)
	y0 = np.floor(y).astype(np.int32)
	x1 = np.minimum(x0 + 1, I - 1)
	y1 = np.minimum(y0 + 1, J - 1)
	fx = x - x0
	fy = y - y0
	top = im[y0, x0] * (1 - fx) + im[y0, x1] * fx
	bot = im[y1, x0] * (1 - fx) + im[y1, x1] * fx
	return top * (1 - fy) + bot * fy


# ------------------------------------------------------- σ → 반지름 보정 테이블
_RTAB = {}


def _radius_coeff(scales, elong):
	"""반지름 R = c·σ_opt 의 비례상수 c를 팬텀으로 측정한다.

	이 필터족(γ정규화 2차 미분)은 스케일 불변이라 이론적으로 R ∝ σ_opt 이므로 상수 하나로 끝난다.
	측정할 때 **σ 목록의 양 끝에서 포화된 쌍은 반드시 버려야 한다** — 최대 σ는 그보다 굵은 모든 R의
	argmax가 되므로, 버킷별 평균 같은 방식은 굵은 쪽 반지름을 통째로 뭉갠다(실제로 σ=(1.2..8.0)에서
	R=6~26이 마지막 버킷에 몰려 R(σ=8)=15.5라는 엉뚱한 값이 나왔다).
	"""
	key = (tuple(scales), float(elong))
	if key in _RTAB:
		return _RTAB[key]
	smax = max(scales)
	sz = int(np.ceil(smax * 10)) + 25
	if sz % 2 == 0:
		sz += 1
	mid = sz // 2
	last = len(scales) - 1
	ratios = []
	for R in range(1, int(np.ceil(smax * 2)) + 2):
		img = np.zeros((sz, sz), np.float32)
		img[mid - R:mid + R + 1, :] = 1.0
		img = cv2.GaussianBlur(img, (0, 0), 1.0)		# SEM처럼 경계 번짐
		resp = []
		for s in scales:
			f = cv2.sepFilter2D(img, cv2.CV_32F, _g1d(max(s * elong, 0.6), 0), -(s ** 2) * _g1d(s, 2))
			resp.append(float(f[mid, mid]))
		si = int(np.argmax(resp))
		if 0 < si < last:								# 포화되지 않은(내부) 쌍만 사용
			ratios.append(R / scales[si])
	c = float(np.median(ratios)) if ratios else 0.78
	_RTAB[key] = c
	return c


_WTAB = {}


def _gate_floor(scales, elong):
	"""dist-리프팅 게이트의 기준 응답: 반지름 2px 섬유의 dist 텐트가 내는 최대 응답.

	거리변환은 섬유 단면에서 높이 R짜리 텐트이고, 그 2차미분 응답은 R에 선형이다.
	'실재하는 가장 가는 섬유(R≈2)'의 응답을 팬텀으로 재서 게이트의 반응 스케일로 쓴다.
	"""
	key = (tuple(scales), float(elong))
	if key in _WTAB:
		return _WTAB[key]
	R = 2.0
	sz = 129
	mid = sz // 2
	prof = np.maximum(R - np.abs(np.arange(sz, dtype=np.float32) - mid), 0.0)
	tent = np.repeat(prof[:, None], sz, axis=1)			# 수평 섬유의 dist 맵 단면
	best = 0.0
	for s in scales:
		f = cv2.sepFilter2D(tent, cv2.CV_32F, _g1d(max(s * elong, 0.6), 0), -(s ** 2) * _g1d(s, 2))
		best = max(best, float(f[mid, mid]))
	_WTAB[key] = best
	return best


def _peak_scale(St, scales):
	"""스케일 스택의 최대점을 log σ에서 포물선 정점으로 보간해 '연속' σ를 만든다.

	하드 argmax를 쓰면 반지름이 σ 목록의 이산값만 취해, 한 섬유 안에서 2.3↔10.1처럼 껑충 튄다
	(실측으로 이 양자화가 테이퍼 추정을 망가뜨렸다). 스케일-공간에서 표준적으로 쓰는 보간이다.
	"""
	S = len(scales)
	si = St.argmax(axis=0)
	a1 = np.take_along_axis(St, si[None], 0)[0]
	a0 = np.take_along_axis(St, np.clip(si - 1, 0, S - 1)[None], 0)[0]
	a2 = np.take_along_axis(St, np.clip(si + 1, 0, S - 1)[None], 0)[0]
	den = a0 - 2.0 * a1 + a2
	frac = np.where(den < 0, 0.5 * (a0 - a2) / np.where(den < 0, den, -1.0), 0.0)
	frac = np.clip(frac, -1.0, 1.0)
	frac[(si == 0) | (si == S - 1)] = 0.0				# 양 끝은 외삽하지 않는다
	lg = np.log(np.asarray(scales, np.float64))
	dl = np.gradient(lg)[si]
	return a1.astype(np.float32), np.exp(lg[si] + frac * dl).astype(np.float32)


# ------------------------------------------------------------- Bézier 기본 연산
def _bern3(t):
	t = np.asarray(t, dtype=np.float64)
	u = 1.0 - t
	return np.stack([u ** 3, 3 * u * u * t, 3 * u * t * t, t ** 3], axis=1)


def _dbern3(t):
	t = np.asarray(t, dtype=np.float64)
	u = 1.0 - t
	return np.stack([-3 * u * u, 3 * (u * u - 2 * u * t), 3 * (2 * u * t - t * t), 3 * t * t], axis=1)


def bez_eval(C, t):
	return _bern3(t) @ C


def bez_tangent(C, t):
	return _dbern3(t) @ C


def _chord_t(P):
	d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
	return d / d[-1] if d[-1] > 0 else np.linspace(0.0, 1.0, len(P))


def fit_cubic(P, refine=2):
	"""점열 P(N,2)에 cubic Bézier를 최소제곱 피팅.

	Bézier는 제어점에 대해 선형이므로 파라미터 t를 고정하면 닫힌 형태의 선형 최소제곱이다.
	t를 곡선 위 최근접점으로 갱신(reparameterize)하며 몇 번 반복해 정확도를 올린다.
	"""
	t = _chord_t(P)
	C = None
	for it in range(refine + 1):
		B = _bern3(t)
		C = np.linalg.lstsq(B, P, rcond=None)[0]
		if it == refine:
			break
		ts = np.linspace(0.0, 1.0, 200)
		Q = _bern3(ts) @ C
		idx = np.argmin(((P[:, None, :] - Q[None, :, :]) ** 2).sum(axis=2), axis=1)
		t = np.maximum.accumulate(ts[idx])			# 단조 증가 유지
		t[0], t[-1] = 0.0, 1.0
		if t[-1] <= t[0]:
			t = _chord_t(P)
			break
	err = np.linalg.norm(_bern3(t) @ C - P, axis=1)
	return C, t, err


def fit_piecewise_cubic(P, tol=1.2, max_seg=4, min_pts=10):
	"""잔차가 tol을 넘으면 최대오차 지점에서 분할해 조각별 cubic Bézier로 맞춘다.

	가정 9는 '섬유 = cubic Bézier'지만, 실제 섬유는 한 장의 SEM 안에서 한 개의 cubic이
	표현할 수 있는 것보다 길게 구불거린다. 조각 수를 max_seg로 묶어 두면 (6)의 과분절과
	가정 사이에서 타협할 수 있다. max_seg=1이면 가정을 엄격히 지킨다.
	"""
	max_depth = int(np.ceil(np.log2(max(max_seg, 1)))) if max_seg > 1 else 0
	segs = []

	def rec(a, b, depth):
		C, t, err = fit_cubic(P[a:b + 1])
		if err.max() <= tol or depth >= max_depth or (b - a + 1) < 2 * min_pts:
			segs.append(C)
			return
		i = a + int(np.argmax(err))
		i = min(max(i, a + min_pts), b - min_pts)
		rec(a, i, depth + 1)
		rec(i, b, depth + 1)

	rec(0, len(P) - 1, 0)
	return segs


# ------------------------------------------------------------------- 섬유 객체
class BFiber():
	"""cubic Bézier 관(tube) 하나. 중심선은 조각별 cubic Bézier, 반지름은 호길이의 1차 함수."""

	def __init__(self, fid, P, th, a, r, sup, segs, r0, r1):
		self.ID = fid
		self.P = P					# (N,2) 추적된 중심선 표본 (x=col, y=row)
		self.th = th				# (N,)  진행 방향각
		self.a = a					# (N,)  리프팅 응답(=Hough 지지도)
		self.r_s = r				# (N,)  국소 반지름 표본
		self.sup = sup				# (N,)  True=직접 관측, False=가림 추정 구간
		self.segs = segs			# [ (4,2) ... ] 제어점
		self.r0, self.r1 = float(r0), float(r1)
		seg_len = np.linalg.norm(np.diff(P, axis=0), axis=1)
		self.length = float(seg_len.sum())
		self.s = np.r_[0.0, np.cumsum(seg_len)] / max(self.length, 1e-9)
		self.support = float(a.mean())
		self.occl_frac = float(1.0 - sup.mean())
		self.z = 0.0
		self.layer = 0
		self.color3f = np.array([0.5, 0.5, 0.5])
		self.bright = 0.0			# 관측 구간의 원본 gray 평균 (표면 판정 근거)
		self.surface = True			# True=표면(최상층) 섬유 → 끊김을 실제 끝으로 본다
		self.ext_len = 0.0			# 가림 가정으로 테두리까지 연장한 길이[px] (양끝 합)
		self.ext0 = 0.0				# 시작 쪽 연장 길이
		self.ext1 = 0.0				# 끝 쪽 연장 길이

	def radius_at(self, s):
		return self.r0 * (1.0 - np.asarray(s)) + self.r1 * np.asarray(s)

	def tangent_angles(self):
		"""표본별 접선 방향각[0,π). 배향 통계의 원자료 — 조각이 아니라 곡선 전체에서 뽑는다."""
		d = np.gradient(self.P, axis=0)
		return np.arctan2(d[:, 1], d[:, 0]) % PI

	def mean_angle(self):
		"""축(axial) 방향의 원형 평균. 0°와 179°가 같은 방향임을 반영해 2θ로 평균한다."""
		ang = self.tangent_angles()
		w = np.gradient(np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=1))])
		c = float((w * np.cos(2 * ang)).sum())
		s = float((w * np.sin(2 * ang)).sum())
		return float((0.5 * np.arctan2(s, c)) % PI)

	def polyline(self, n=None):
		"""조각별 Bézier를 이어 붙인 폴리라인 (x, y)."""
		out = []
		for si, C in enumerate(self.segs):
			k = n or max(int(self.length / max(len(self.segs), 1)) + 2, 8)
			t = np.linspace(0.0, 1.0, k)
			Q = bez_eval(C, t)
			out.append(Q if si == 0 else Q[1:])
		return np.vstack(out) if out else self.P.copy()

	def samples_on_bezier(self, ds=1.0):
		"""Bézier 위를 호길이 ds 간격으로 샘플링 → (xy, s, radius)."""
		Q = self.polyline(n=max(int(self.length) + 4, 12))
		seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
		cum = np.r_[0.0, np.cumsum(seg)]
		total = cum[-1]
		if total <= 0:
			return self.P.copy(), np.zeros(len(self.P)), self.radius_at(np.zeros(len(self.P)))
		want = np.arange(0.0, total + 1e-9, ds)
		xs = np.interp(want, cum, Q[:, 0])
		ys = np.interp(want, cum, Q[:, 1])
		s = want / total
		return np.stack([xs, ys], axis=1), s, self.radius_at(s)


class _MBallShim():
	"""_6_Stats / 기존 렌더러가 기대하는 .MFibers 인터페이스만 제공하는 얇은 어댑터."""

	def __init__(self, mfibers):
		self.MFibers = mfibers


# ------------------------------------------------ (x,y,θ) 리프팅(3D 누산기) 캐시
_LIFT_CACHE = {}


def _build_lift(gray01, thetas, scales, elong, crop_bottom, dist=None):
	"""3D Hough 누산기 A(x,y,θ)와 그 자리의 반지름 RAD(x,y,θ)를 만든다.

	각 방향 θ마다 이미지를 회전해 섬유를 수평으로 만든 뒤, '섬유 방향으로는 길게(σ·elong)
	가로 방향으로는 2차 미분(σ)' 하는 분리형(separable) 비등방 능선 필터를 건다.
	회전 + sepFilter2D로 하면 큰 2D 커널을 직접 만들 때보다 훨씬 싸다.
	스케일 축은 여기서 최대값으로 접어(collapse) 누산기를 3차원으로 유지한다.

	dist(전경 거리변환, px)가 주어지면 blob 게이트를 곱한다 — SEM은 가장자리 발광(edge
	brightening) 때문에 굵은 섬유가 '밝은 테두리 2줄 + 어두운 몸통'으로 찍혀, 명암만 보면
	테두리가 σ≈2의 가짜 가는 섬유로 검출된다(06_256에서 실측: 테두리 흔적이 씨앗 우선순위를
	독점해 진짜 중심선 추적을 claim으로 토막 냈다). 거리변환은 단면이 높이 R짜리 텐트라
	같은 방향성 2차미분을 걸면 medial axis에서만 응답이 서고 테두리(경사면)에서는 0이다.
	이 응답으로 소프트 게이트 EPS + (1-EPS)·W/(W+w0)를 만들어 σ별 응답에 곱한다.
	바닥 EPS를 남기는 이유: 가림(occlusion) 구간은 위 섬유의 blob 안이라 dist 게이트가
	제 방향에 안 설 수 있는데, 추적의 저임계(thr_cont) 보행까지 죽이면 하층 복원이 망가진다.
	"""
	J, I = gray01.shape
	K = len(thetas)
	dkey = (None if dist is None else
			hashlib.blake2b(np.ascontiguousarray(dist).tobytes(), digest_size=16).hexdigest())
	key = (hashlib.blake2b(np.ascontiguousarray(gray01).tobytes(), digest_size=16).hexdigest(),
		   dkey, K, tuple(scales), float(elong), int(crop_bottom))
	if key in _LIFT_CACHE:
		return _LIFT_CACHE[key]

	pad, (top, left) = _pad_square(gray01)
	c_rad = _radius_coeff(scales, elong)
	A = np.zeros((K, J, I), np.float32)
	RAD = np.zeros((K, J, I), np.float32)
	kxs = [_g1d(max(s * elong, 0.6), 0) for s in scales]
	kys = [-(s ** 2) * _g1d(s, 2) for s in scales]
	EPS_GATE = 0.15
	if dist is not None:
		pad_d = _pad_square(dist.astype(np.float32))[0]
		w0 = 0.5 * _gate_floor(scales, elong)	# R≈2 텐트 응답의 절반 → R=2도 게이트 ~0.7 통과

	for k, th in enumerate(thetas):
		deg = np.degrees(th)
		rot = _rot(pad, deg)					# 방향 θ → 수평
		St = np.stack([cv2.sepFilter2D(rot, cv2.CV_32F, kxs[si], kys[si])
					   for si in range(len(scales))], axis=0)
		if dist is not None:
			rot_d = _rot(pad_d, deg)
			Sd = np.stack([cv2.sepFilter2D(rot_d, cv2.CV_32F, kxs[si], kys[si])
						   for si in range(len(scales))], axis=0)
			W = np.maximum(Sd, 0.0)
			St *= EPS_GATE + (1.0 - EPS_GATE) * W / (W + w0)
		best, sig = _peak_scale(St, scales)
		bb = _rot(best, -deg)
		rr = _rot(c_rad * sig, -deg)
		A[k] = bb[top:top + J, left:left + I]
		RAD[k] = rr[top:top + J, left:left + I]

	np.maximum(A, 0.0, out=A)
	A[:, :2, :] = A[:, -2:, :] = A[:, :, :2] = A[:, :, -2:] = 0.0	# 회전/패딩 경계 인공물 제거
	if crop_bottom > 0:
		A[:, J - crop_bottom:, :] = 0.0			# SEM 정보바(스케일바/글자) 제거
	_LIFT_CACHE.clear()							# 이미지/파라미터가 바뀌면 통째로 교체
	_LIFT_CACHE[key] = (A, RAD)
	return A, RAD


# ================================================================== 메인 클래스
class _8_Bezier3D():
	"""(x,y,θ) 3D Hough 리프팅 → 교차 보존 추적 → cubic Bézier 관 → over/under 층 z.

	노출:
	  fibers        : BFiber 리스트 (제어점 + 선형 반지름 + 층 z + 가림 비율)
	  A, RAD        : 3D 누산기와 반지름 맵
	  crossings     : [(over_fid, under_fid, x, y)]
	  *_bgr         : 시각화 이미지들
	  as_mballs()   : _6_Stats에 그대로 물릴 수 있는 metaball 어댑터
	"""

	def __init__(self, CVpre, n_theta=18, scales=(1.2, 1.8, 2.6, 3.8, 5.5, 8.0), elong=2.5,
				 sensitivity=1.0, step=1.5, turn_max_deg=6.0, gap_max=16.0, min_len=14.0,
				 bezier_tol=1.2, max_seg=4, min_aspect=1.0, nm_per_px=None, crop_bottom=0):
		# turn_max_deg는 'step 1회당' 허용 회전이다. 곧 최소 곡률반경 ≈ step/radians(turn_max).
		# 기본값 6°/1.5px → 곡률반경 ≈ 14px. 14°로 두면 6px까지 휘어 얕은 교차에서 옆 섬유로
		# 옮겨 타 버린다(실측으로 궤적 길이가 이미지 대각선을 넘고 반지름이 진동했다).
		self.gray = CVpre.gray
		self.shape = self.gray.shape[:2]
		self.n_theta = int(n_theta)
		self.scales = tuple(float(s) for s in scales)
		self.elong = float(elong)
		self.step = float(step)
		self.turn_max = np.radians(float(turn_max_deg))
		self.gap_max = float(gap_max)
		self.min_len = float(min_len)
		self.min_aspect = float(min_aspect)
		self.scale = float(nm_per_px) if nm_per_px else 1.0
		self.unit = "nm" if nm_per_px else "px"
		self.crop_bottom = int(crop_bottom)
		self.thetas = np.arange(self.n_theta) * (PI / self.n_theta)
		self.turns = np.linspace(-self.turn_max, self.turn_max, 9)

		# --- A) 3D 누산기 (x, y, θ) --- (dist0 게이트: SEM 가장자리 발광의 테두리 응답 억제)
		g = CVpre.hist.astype(np.float32) / 255.0
		self.A, self.RAD = _build_lift(g, self.thetas, self.scales, self.elong, int(crop_bottom),
									   dist=getattr(CVpre, "dist0", None))
		self.Amax = self.A.max(axis=0)
		self.Karg = self.A.argmax(axis=0).astype(np.int32)

		base = _otsu_float(self.Amax)
		self.thr_seed = base * float(sensitivity)
		self.thr_cont = 0.45 * self.thr_seed		# 추적 중에는 느슨하게
		self.thr_jump = 0.85 * self.thr_seed		# 가림을 뛰어넘은 '건너편'은 확실해야

		# --- B) 리프팅 공간에서 교차를 통과하며 추적 ---
		self.claim = np.zeros((self.n_theta,) + self.shape, np.int16)
		self.n_seeds, tracks = self._trace_all()

		# --- C) cubic Bézier + 선형 반지름 피팅 ---
		self.hist01 = g
		self.bez_tol = float(bezier_tol)
		self.max_seg = int(max_seg)
		self.fibers = self._fit_all(tracks, bezier_tol, max_seg)

		# --- C2) 번들 분해 — 얕은 골로 붙은 '가는 여러 가닥'이 굵은 관 하나로 잡힌 경우 ---
		self._split_bundles()

		# --- D) over/under → 층 z ---
		self.crossings = self._find_crossings()
		self._resolve_depth()

		# --- E) 하층 섬유의 가림 연장: 표면이 아닌데 화면 안에서 끝나면 테두리까지 이어진다고 가정 ---
		self._extend_to_border()

		# 색: 층 순서를 무지개로 (아래=파랑, 위=빨강)
		for f in self.fibers:
			t = 0.0 if len(self.fibers) < 2 else (f.z - self.z_lo) / max(self.z_hi - self.z_lo, 1e-9)
			col = cv2.applyColorMap(np.uint8([[np.clip(t, 0, 1) * 255]]), cv2.COLORMAP_JET)[0, 0]
			f.color3f = np.array([col[0], col[1], col[2]], float) / 255.0

		# 통계 요약 (Bézier 고유 — 호길이 가중)
		self._summarize()
		self._render()

	# ------------------------------------------------------------ 리프팅 샘플링
	def _sample(self, arr3, x, y, th):
		"""3D 누산기를 (x, y) 이중선형 + θ 선형 보간으로 샘플. θ는 π 주기."""
		K = self.n_theta
		fk = (np.asarray(th) % PI) / (PI / K)
		k0 = np.floor(fk).astype(np.int32) % K
		w = fk - np.floor(fk)
		k1 = (k0 + 1) % K
		if np.ndim(fk) == 0:
			a0 = _bilinear(arr3[int(k0)], x, y)
			a1 = _bilinear(arr3[int(k1)], x, y)
		else:
			xs, ys = np.atleast_1d(x), np.atleast_1d(y)
			a0 = np.array([_bilinear(arr3[int(kk)], xx, yy) for kk, xx, yy in zip(k0, xs, ys)])
			a1 = np.array([_bilinear(arr3[int(kk)], xx, yy) for kk, xx, yy in zip(k1, xs, ys)])
		return (1.0 - w) * a0 + w * a1

	def _kidx(self, th):
		return int(np.rint((th % PI) / (PI / self.n_theta))) % self.n_theta

	# --------------------------------------------------------------- B) 추적
	def _seeds(self):
		"""(x,y,θ) 공간의 국소 최대 = 방향이 확정된 '섬유 조각 토큰'.

		θ 방향으로도 국소 최대를 요구하지만, 교차점에서는 서로 다른 θ에 두 개의 봉우리가
		동시에 서므로 둘 다 살아남는다. 이것이 겹침을 푸는 지점이다.
		"""
		K = self.n_theta
		ker = np.ones((3, 3), np.uint8)
		peaks = []
		for k in range(K):
			a = self.A[k]
			loc = a >= cv2.dilate(a, ker)					# 2D 국소 최대(평탄부 포함)
			nb = (a >= self.A[(k - 1) % K]) & (a >= self.A[(k + 1) % K])
			m = loc & nb & (a >= self.thr_seed)
			rr, cc = np.nonzero(m)
			if rr.size:
				peaks.append(np.stack([np.full(rr.size, k), rr, cc, a[rr, cc]], axis=1))
		if not peaks:
			return np.zeros((0, 4))
		P = np.vstack(peaks)
		return P[np.argsort(-P[:, 3])]

	def _recenter(self, x, y, phi, r):
		"""진행 방향의 법선을 따라 응답 최대점으로 되돌린다(ridge re-centering).

		재중심화가 없으면 궤적이 굵은 섬유의 중심에서 밀려 가장자리를 타게 되고, 가장자리에서는
		최적 σ가 작아지므로 반지름 표본이 흔들려 선형 테이퍼 회귀에 헛기울기가 생긴다.
		CT-FIRE 등 능선 추적기가 공통으로 쓰는 보정이다. 포물선 보간으로 부화소까지 맞춘다.
		"""
		J, I = self.shape
		w = max(2.0, 0.6 * r)
		nx, ny = -np.sin(phi), np.cos(phi)
		us = np.linspace(-w, w, int(2 * np.ceil(w)) + 1)
		vals = []
		for u in us:
			px, py = x + u * nx, y + u * ny
			if not (0 <= px < I and 0 <= py < J):
				vals.append(-1.0)
			else:
				vals.append(float(self._sample(self.A, px, py, phi)))
		vals = np.asarray(vals)
		i = int(np.argmax(vals))
		u = us[i]
		if 0 < i < len(us) - 1:					# 포물선 정점으로 부화소 보정
			a0, a1, a2 = vals[i - 1], vals[i], vals[i + 1]
			den = a0 - 2 * a1 + a2
			if den < 0:
				u += (us[1] - us[0]) * 0.5 * (a0 - a2) / den
		return x + u * nx, y + u * ny

	def _walk(self, x, y, phi, fid):
		"""한 방향으로 걸어간다. 반환: [(x, y, phi, a, r, supported)]"""
		J, I = self.shape
		out = []
		seen = {}						# 루프 차단용: 양자화 위치 → 그때의 step 번호
		r_hist = []
		max_steps = int(4 * (J + I) / self.step)
		for nstep in range(max_steps):
			accepted = False
			# 진행 중 반지름의 기준값. 가정 9에 따라 반지름은 '선형'으로 천천히 변하므로,
			# 갑자기 굵기가 달라지는 후보는 다른 섬유로 옮겨 탄 것이다 → 벌점.
			r_ref = float(np.median(r_hist[-15:])) if len(r_hist) >= 5 else None

			# 1) 정상 보행: 곡률 한계 안에서 가장 지지도 높은 방향
			bs, bphi, bx, by = -1.0, phi, x, y
			for d in self.turns:
				ph = phi + d
				nx = x + self.step * np.cos(ph)
				ny = y + self.step * np.sin(ph)
				if not (0 <= nx < I and 0 <= ny < J):
					continue
				a = float(self._sample(self.A, nx, ny, ph))
				sc = a * (1.0 - 0.30 * abs(d) / self.turn_max)		# 직진 선호(곡률 벌점)
				if r_ref is not None:
					rc = float(self._sample(self.RAD, nx, ny, ph))
					sc *= 1.0 / (1.0 + ((rc - r_ref) / (0.35 * r_ref)) ** 2)
				if sc > bs:
					bs, bphi, bx, by = sc, ph, nx, ny
			if bs >= self.thr_cont:
				r = float(self._sample(self.RAD, bx, by, bphi))
				bx, by = self._recenter(bx, by, bphi, r)
				bx = float(np.clip(bx, 0, I - 1.001))
				by = float(np.clip(by, 0, J - 1.001))
				a = float(self._sample(self.A, bx, by, bphi))
				r = float(self._sample(self.RAD, bx, by, bphi))
				k = self._kidx(bphi)
				c = self.claim[k, min(int(round(by)), J - 1), min(int(round(bx)), I - 1)]
				if c != 0 and c != fid + 1:
					break										# 이미 추적된 같은 섬유 → 종료
				cell = (int(bx) // 3, int(by) // 3)
				if nstep - seen.get(cell, nstep) > 15:
					break										# 예전에 지난 곳으로 되돌아옴 → 루프
				seen[cell] = nstep
				# '관측'과 '추정'의 구분: 직접 증거(a >= thr_seed)가 있을 때만 관측으로 센다.
				# 약한 증거로 걸어간 구간은 가려진 하층으로 보고 복원 길이에 포함한다.
				out.append((bx, by, bphi, a, r, a >= self.thr_seed))
				self._claim_at(bx, by, k, fid, r)
				r_hist.append(r)
				x, y, phi = bx, by, bphi
				accepted = True

			if accepted:
				continue

			# 2) 가림 도약(occlusion jump): 응답이 끊긴 구간을 곡률 한계 내에서 뛰어넘는다.
			#    성공하면 그 사이 구간은 '복원된 하층 섬유'로 기록(supported=False).
			jumped = False
			for ds in np.arange(2.0 * self.step, self.gap_max + 1e-6, self.step):
				bs, bphi, bx, by = -1.0, phi, x, y
				for d in self.turns * 0.5:						# 도약 중에는 거의 직진만
					ph = phi + d
					nx = x + ds * np.cos(ph)
					ny = y + ds * np.sin(ph)
					if not (0 <= nx < I and 0 <= ny < J):
						continue
					a = float(self._sample(self.A, nx, ny, ph))
					if r_ref is not None:						# 건너편도 같은 굵기여야 같은 섬유다
						rc = float(self._sample(self.RAD, nx, ny, ph))
						a *= 1.0 / (1.0 + ((rc - r_ref) / (0.35 * r_ref)) ** 2)
					if a > bs:
						bs, bphi, bx, by = a, ph, nx, ny
				if bs >= self.thr_jump:
					k = self._kidx(bphi)
					c = self.claim[k, min(int(round(by)), J - 1), min(int(round(bx)), I - 1)]
					if c != 0 and c != fid + 1:
						break
					n_ins = max(int(ds / self.step), 1)
					for j in range(1, n_ins + 1):
						u = j / n_ins
						ix = x + (bx - x) * u
						iy = y + (by - y) * u
						rr = float(self._sample(self.RAD, ix, iy, bphi))
						out.append((ix, iy, bphi, float(bs), rr,
									j == n_ins and bs >= self.thr_seed))
						self._claim_at(ix, iy, self._kidx(bphi), fid, rr)
					x, y, phi = bx, by, bphi
					jumped = True
					break
			if not jumped:
				break
		return out

	def _claim_at(self, x, y, k, fid, r=1.0, band=2):
		"""추적한 섬유가 자기 '폭'만큼을 점유하게 한다.

		점유 반경을 1px로 고정하면 폭 20px짜리 굵은 섬유에서 능선 응답의 평탄부마다 씨앗이 남아
		한 섬유에 평행 궤적이 여러 개 생긴다. 국소 반지름에 비례해 점유해야 한 섬유가 한 궤적이 된다.
		θ도 ±band 슬라이스를 함께 점유한다(단, 교차 판정 하한 25°보다 좁게 유지).

		빈 셀만 점유하고 남의 점유는 절대 덮어쓰지 않는다 — 점유 반경(0.7r)이 걸음 폭(step)보다
		커서, 덮어쓰면 다음 걸음의 침범 검사 셀을 직전 걸음이 자기 값으로 미리 칠해 버려
		_walk의 '이미 추적된 섬유' 검사가 영원히 통과된다(check_256 장축이 3중 검출된 원인).
		band=2(20°)인 이유도 같은 사건: 굵은 획은 θ 응답 폭이 넓어 2슬라이스 떨어진 씨앗이
		살아남아 그 오프셋을 유지한 채 같은 능선을 재추적했다. 20°는 하한 25° 미만이다.
		"""
		J, I = self.shape
		rad = max(int(round(0.7 * r)), 1)
		x0, x1 = max(0, int(x) - rad), min(I, int(x) + rad + 1)
		y0, y1 = max(0, int(y) - rad), min(J, int(y) + rad + 1)
		for kk in range(k - band, k + band + 1):
			reg = self.claim[kk % self.n_theta, y0:y1, x0:x1]
			reg[reg == 0] = fid + 1

	def _trace_all(self):
		seeds = self._seeds()
		tracks = []
		for k, r, c, _a in seeds:
			k, r, c = int(k), int(r), int(c)
			if self.claim[k, r, c] != 0:
				continue
			fid = len(tracks)
			phi = self.thetas[k]
			x0, y0 = float(c), float(r)
			self._claim_at(x0, y0, k, fid, float(self.RAD[k, r, c]))
			fwd = self._walk(x0, y0, phi, fid)
			bwd = self._walk(x0, y0, phi + PI, fid)
			a0 = float(self._sample(self.A, x0, y0, phi))
			r0 = float(self._sample(self.RAD, x0, y0, phi))
			seq = bwd[::-1] + [(x0, y0, phi, a0, r0, True)] + fwd
			if len(seq) < 4:
				continue
			P = np.array([[s[0], s[1]] for s in seq], float)
			if np.linalg.norm(np.diff(P, axis=0), axis=1).sum() < self.min_len:
				continue
			tracks.append(seq)
		return len(seeds), tracks

	# ------------------------------------------------------- C) Bézier 피팅
	def _fit_all(self, tracks, tol, max_seg):
		fibers = []
		for seq in tracks:
			P = np.array([[s[0], s[1]] for s in seq], float)
			th = np.array([s[2] for s in seq], float)
			a = np.array([s[3] for s in seq], float)
			r = np.array([s[4] for s in seq], float)
			sup = np.array([s[5] for s in seq], bool)
			segs = fit_piecewise_cubic(P, tol=tol, max_seg=max_seg)

			# 반지름은 가정 9대로 섬유 전체에서 호길이의 1차 함수로 회귀한다.
			d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
			s = d / d[-1] if d[-1] > 0 else np.zeros(len(P))
			# 교차부에서는 두 섬유가 겹쳐 '더 굵은 하나'처럼 보여 스케일 최대가 튄다.
			# 호길이 방향 중앙값 필터로 그 스파이크를 먼저 없앤다.
			r_sm = _median_along(r, k=max(int(6.0 / self.step), 2))

			M = np.stack([1.0 - s, s], axis=1)
			w = sup.astype(float) * 0.85 + 0.15					# 가림 추정 구간은 약하게 반영
			# 끝단(섬유가 화면을 벗어나거나 가림으로 끊긴 곳)은 응답이 약해 반지름이 편향된다.
			# 그런데 선형 회귀에서 s=0,1 값이 곧 r0,r1이므로 끝단 편향이 그대로 테이퍼가 된다 → 감쇠.
			w = w * np.clip(np.minimum(s, 1.0 - s) / 0.08, 0.25, 1.0)
			sol = np.linalg.lstsq(M * w[:, None], r_sm * w, rcond=None)[0]
			# MAD 기반 IRLS로 남은 이상치의 영향을 더 줄인다.
			for _ in range(3):
				res = np.abs(M @ sol - r_sm)
				sc = max(1.4826 * float(np.median(res)), 0.25)
				w2 = w / (1.0 + (res / (2.0 * sc)) ** 2)
				sol = np.linalg.lstsq(M * w2[:, None], r_sm * w2, rcond=None)[0]
			r0, r1 = float(max(sol[0], 0.3)), float(max(sol[1], 0.3))
			# 종횡비 조건: 자기 지름보다 짧은 관은 섬유 관측이 아니라 교차부의 덩어리다.
			# (없으면 반지름 18px·길이 14px짜리 '원형 blob'이 섬유로 남는다)
			if d[-1] < self.min_aspect * (r0 + r1):
				continue
			f = BFiber(len(fibers), P, th, a, r_sm, sup, segs, r0, r1)
			f.r_raw = r
			fibers.append(f)
		return fibers

	# ------------------------------------------------- C2) 번들(묶음) 분해
	@staticmethod
	def _profile_peaks(v, min_h=0.35, min_prom=0.10):
		"""1D 단면에서 (위치, 좌우 골 위치)를 갖는 국소 최대들을 prominence로 고른다."""
		U = len(v)
		out = []
		i = 1
		while i < U - 1:
			if v[i] >= v[i - 1] and v[i] >= v[i + 1] and v[i] >= min_h:
				l, minl, larg = i - 1, v[i], i
				while l >= 0 and v[l] <= v[i]:
					if v[l] < minl:
						minl, larg = v[l], l
					l -= 1
				r, minr, rarg = i + 1, v[i], i
				while r < U and v[r] <= v[i]:
					if v[r] < minr:
						minr, rarg = v[r], r
					r += 1
				if v[i] - max(minl, minr) >= min_prom:
					out.append((i, larg, rarg))
					i = r - 1				# 같은 봉우리 재검출 방지
			i += 1
		return out

	def _split_bundles(self):
		"""반지름이 유난히 큰 섬유의 단면에 '내부 밝은 선'이 여럿이면 번들로 보고 가닥으로 쪼갠다.

		SEM에서 가는 섬유 여러 가닥이 얕은 골로 붙어 있으면 threshold blob이 하나로 합쳐지고,
		γ-정규화 스케일-공간은 큰 구조에 유리해서 묶음 전체가 굵은 관 하나(σ≈밴드 반폭)로
		잡힌다(05_256 하단 실측). 판정 지표는 '내부(|u|<0.85R)에 밝은 봉우리가 동시에 2개
		이상인 단면의 비율'이다 — 실측으로 번들 0.44 vs 진짜 굵은 섬유 0.11~0.19로 갈렸다.
		(진짜 원통도 정수리 하이라이트 선 하나는 가질 수 있어 '봉우리 1개' 기준은 오판한다.)
		번들로 판정되면 단면 봉우리들을 u-연속성으로 이어 가닥 궤적을 만들고, 원래의 굵은
		track을 가닥 track들로 바꿔 전체를 다시 피팅한다.
		"""
		if len(self.fibers) < 2:
			return False
		med_all = float(np.median([np.median(f.r_s) for f in self.fibers]))
		keep, add, split_any = [], [], False
		for f in self.fibers:
			rm = float(np.median(f.r_s))
			seq0 = list(zip(f.P[:, 0], f.P[:, 1], f.th, f.a, f.r_raw, f.sup))
			if rm < 8.0 or rm < 1.5 * med_all:
				keep.append(seq0)
				continue
			# 법선 단면 프로파일 스택
			xy, s, _r = f.samples_on_bezier(2.0)
			t = np.gradient(xy, axis=0)
			t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
			nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
			W = rm + 4.0
			us = np.arange(-W, W + 0.5, 1.0)
			J, I = self.shape
			hits, rows = 0, []
			for j in range(len(xy)):
				px = np.clip(xy[j, 0] + us * nrm[j, 0], 0, I - 1.001)
				py = np.clip(xy[j, 1] + us * nrm[j, 1], 0, J - 1.001)
				v = _bilinear(self.hist01, px, py)
				pk = self._profile_peaks(v)
				rows.append((pk, v))
				if sum(1 for i, _l, _r in pk if abs(us[i]) < 0.85 * rm) >= 2:
					hits += 1
			if hits < 0.35 * len(xy):
				keep.append(seq0)					# 동시 다봉 없음 → 진짜 굵은 섬유
				continue
			# 봉우리를 u-연속성으로 이어 가닥 궤적 생성
			GAP = 12								# 라벨/교차로 봉우리가 잠깐 사라져도 잇는다(×2px)
			active, done = [], []					# [ {u, j, pts:[...]}, ... ]
			for j, (pk, v) in enumerate(rows):
				used = set()
				for i, larg, rarg in pk:
					u = float(us[i])
					best, bd = None, 3.5
					for tr in active:
						if id(tr) in used or j - tr["j"] > GAP:
							continue
						if abs(u - tr["u"]) < bd:
							best, bd = tr, abs(u - tr["u"])
					if best is None:
						best = {"u": u, "j": j, "pts": []}
						active.append(best)
					used.add(id(best))
					phi = float(np.arctan2(t[j, 1], t[j, 0]))
					px = float(np.clip(xy[j, 0] + u * nrm[j, 0], 0, I - 1.001))
					py = float(np.clip(xy[j, 1] + u * nrm[j, 1], 0, J - 1.001))
					# 가닥 반지름 = 반높이폭(HWHM). 골까지의 거리는 옆 가닥/배경까지 포함해 과대해진다.
					half = v[i] - 0.5 * (v[i] - max(v[larg], v[rarg]))
					il = i
					while il > 0 and v[il - 1] >= half and il - 1 >= larg:
						il -= 1
					ir = i
					while ir < len(v) - 1 and v[ir + 1] >= half and ir + 1 <= rarg:
						ir += 1
					rr = float(np.clip(0.6 * (us[ir] - us[il]), 1.0, 0.6 * rm))
					av = float(self._sample(self.A, px, py, phi))
					best["pts"].append((px, py, phi, av, rr, True))
					best["u"], best["j"] = u, j
				still = []
				for tr in active:
					(done if j - tr["j"] > GAP else still).append(tr)
				active = still
			done += active
			strands = []
			min_strand = max(self.min_len, 0.2 * f.length)	# 조각 가닥은 노이즈로 보고 버린다
			for tr in done:
				if len(tr["pts"]) < 4:
					continue
				Q = np.array([[p[0], p[1]] for p in tr["pts"]])
				if np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() >= min_strand:
					strands.append(tr["pts"])
			if len(strands) >= 2:					# 가닥이 2개 이상 나올 때만 실제로 쪼갠다
				add += strands
				split_any = True
			else:
				keep.append(seq0)
		if not split_any:
			return False
		self.fibers = self._fit_all(keep + add, self.bez_tol, self.max_seg)
		return True

	# --------------------------------------------------- D) 교차와 over/under
	def _find_crossings(self):
		"""두 섬유가 큰 각도로 만나는 지점을 찾고, 어느 쪽이 위인지 판정한다.

		판정 근거 두 가지를 결합한다.
		  · 지지도 연속성 : 교차부에서 자기 θ의 응답이 유지되는 쪽이 위. 가려진 쪽은 꺼진다.
		  · 광도(2010 z∝밝기) : 평균이 더 밝은 섬유가 위.
		"""
		from collections import defaultdict
		cell = 8
		buckets = defaultdict(list)
		for f in self.fibers:
			for i in range(0, len(f.P), 2):
				x, y = f.P[i]
				buckets[(int(y) // cell, int(x) // cell)].append((f.ID, i))

		cand = {}
		for items in buckets.values():
			for ii in range(len(items)):
				f1, i1 = items[ii]
				for jj in range(ii + 1, len(items)):
					f2, i2 = items[jj]
					if f1 == f2:
						continue
					A_, B_ = self.fibers[f1], self.fibers[f2]
					p, q = A_.P[i1], B_.P[i2]
					dist = float(np.hypot(*(p - q)))
					if dist > A_.radius_at(A_.s[i1]) + B_.radius_at(B_.s[i2]) + 2.0:
						continue
					dth = abs(A_.th[i1] - B_.th[i2]) % PI
					dth = min(dth, PI - dth)
					if dth < np.radians(25.0):
						continue							# 평행 겹침은 교차로 보지 않는다
					key = (min(f1, f2), max(f1, f2))
					if key not in cand or dist < cand[key][0]:
						cand[key] = (dist, (p + q) * 0.5, i1 if f1 < f2 else i2, i2 if f1 < f2 else i1)

		out = []
		gray = self.gray.astype(np.float32)
		for (f1, f2), (_d, mid, i1, i2) in cand.items():
			A_, B_ = self.fibers[f1], self.fibers[f2]
			w = 2.0 + A_.radius_at(A_.s[i1]) + B_.radius_at(B_.s[i2])
			s1 = self._local_support(A_, mid, w)
			s2 = self._local_support(B_, mid, w)
			g1 = float(_bilinear(gray, A_.P[:, 0], A_.P[:, 1]).mean())
			g2 = float(_bilinear(gray, B_.P[:, 0], B_.P[:, 1]).mean())
			score = (s1 - s2) + 0.01 * (g1 - g2)			# +면 f1이 위
			over, under = (f1, f2) if score >= 0 else (f2, f1)
			out.append((over, under, float(mid[0]), float(mid[1])))
		return out

	def _local_support(self, f, mid, w):
		"""교차 근방에서 이 섬유의 '자기 방향 응답'이 전체 평균 대비 얼마나 유지되는가."""
		d = np.linalg.norm(f.P - np.asarray(mid, float), axis=1)
		m = d <= w
		if not m.any():
			return 0.0
		base = max(float(f.a.mean()), 1e-9)
		local = float(f.a[m].mean()) * (0.55 if not f.sup[m].all() else 1.0)
		return local / base

	def _resolve_depth(self):
		"""광도로 초기화한 뒤 z[over] >= z[under] + 1 제약을 반복 완화로 만족시킨다."""
		n = len(self.fibers)
		if n == 0:
			self.z_lo = self.z_hi = 0.0
			return
		gray = self.gray.astype(np.float32)
		b = np.array([float(_bilinear(gray, f.P[:, 0], f.P[:, 1]).mean()) for f in self.fibers])
		sd = b.std()
		z = (b - b.mean()) / sd if sd > 0 else np.zeros(n)
		rel = [(o, u) for (o, u, _x, _y) in self.crossings]
		for _ in range(120):
			moved = 0.0
			for o, u in rel:
				deficit = (z[u] + 1.0) - z[o]
				if deficit > 0:
					z[o] += deficit * 0.5
					z[u] -= deficit * 0.5
					moved += deficit
			if moved < 1e-6:
				break
		z -= z.mean()
		self.layer_z = z
		self.z_lo, self.z_hi = float(z.min()), float(z.max())
		rng = max(self.z_hi - self.z_lo, 1e-9)
		for f in self.fibers:
			f.z = float(z[f.ID])
			f.layer = int(np.clip(round((f.z - self.z_lo) / rng * 6), 0, 6))

	def _extend_to_border(self, margin=8.0, min_spread=12.0):
		"""표면(최상층)이 아닌 섬유의 끊긴 끝을 화면 테두리까지 직선 연장한다.

		SEM은 tip에 가까운 위층 섬유일수록 밝게 찍히므로, 섬유별 관측 구간의 원본 gray
		평균을 밝기로 삼아 Otsu로 표면/하층을 가른다. 하층 섬유가 화면 안쪽(테두리에서
		margin 이상)에서 끝나 있으면 '위 섬유에 가려 안 보일 뿐 계속 이어진다'고 가정하고
		끝 접선 방향으로 경계(아래쪽은 정보바 위)까지 연장한다. 연장 구간은 sup=False로
		기록되어 support_bgr에 빨강(추정)으로 그려지고 가림복원 길이에 포함된다.
		섬유 간 밝기 편차가 min_spread 미만이면(합성 팬텀처럼 층 구분이 없는 경우)
		전부 표면으로 보고 아무것도 연장하지 않는다.
		교차/깊이(_find_crossings, _resolve_depth)는 관측 궤적으로 이미 계산된 뒤라
		연장이 가짜 교차를 만들지 않는다.
		"""
		if not self.fibers:
			return
		gray = self.gray.astype(np.float32)
		b = np.empty(len(self.fibers))
		for i, f in enumerate(self.fibers):
			pts = f.P[f.sup] if f.sup.any() else f.P
			b[i] = float(_bilinear(gray, pts[:, 0], pts[:, 1]).mean())
			f.bright = b[i]
		if float(b.max() - b.min()) < min_spread:
			return
		t8 = cv2.threshold(np.uint8(np.clip(b, 0, 255)).reshape(-1, 1), 0, 255,
						   cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
		J, I = self.shape
		y_max = float(J - 1 - max(self.crop_bottom, 0))
		for f in self.fibers:
			f.surface = f.bright > t8
			if f.surface:
				continue
			for end in (0, 1):
				C = f.segs[0] if end == 0 else f.segs[-1]
				p = np.asarray(C[0] if end == 0 else C[3], float)
				d = bez_tangent(C, [0.0 if end == 0 else 1.0])[0]
				d = -d if end == 0 else d				# 항상 섬유 바깥쪽으로
				nn = float(np.linalg.norm(d))
				if nn < 1e-9:
					continue
				d /= nn
				if (p[0] < margin or p[0] > I - 1 - margin or
						p[1] < margin or p[1] > y_max - margin):
					continue							# 이미 테두리/정보바에 닿아 있음
				ts = []
				if d[0] > 1e-9:
					ts.append((I - 1 - p[0]) / d[0])
				elif d[0] < -1e-9:
					ts.append(-p[0] / d[0])
				if d[1] > 1e-9:
					ts.append((y_max - p[1]) / d[1])
				elif d[1] < -1e-9:
					ts.append(-p[1] / d[1])
				L = min((t for t in ts if t > 0), default=0.0)
				if L < 2.0:
					continue
				q = p + d * L
				r_end = f.r0 if end == 0 else f.r1
				npts = max(int(L / 2.0), 2)
				us = np.linspace(L / npts, L, npts)
				new_xy = p[None, :] + d[None, :] * us[:, None]
				if end == 0:							# 앞쪽 연장: 테두리→시작점 순서로 붙인다
					f.P = np.vstack([new_xy[::-1], f.P])
					f.th = np.r_[np.full(npts, np.arctan2(-d[1], -d[0])), f.th]
					f.a = np.r_[np.zeros(npts), f.a]
					f.r_s = np.r_[np.full(npts, r_end), f.r_s]
					f.sup = np.r_[np.zeros(npts, bool), f.sup]
					f.segs.insert(0, np.stack([q, p + d * (2 * L / 3), p + d * (L / 3), p]))
				else:
					f.P = np.vstack([f.P, new_xy])
					f.th = np.r_[f.th, np.full(npts, np.arctan2(d[1], d[0]))]
					f.a = np.r_[f.a, np.zeros(npts)]
					f.r_s = np.r_[f.r_s, np.full(npts, r_end)]
					f.sup = np.r_[f.sup, np.zeros(npts, bool)]
					f.segs.append(np.stack([p, p + d * (L / 3), p + d * (2 * L / 3), q]))
				if end == 0:
					f.ext0 += L
				else:
					f.ext1 += L
				f.ext_len += L
			if f.ext_len > 0:							# 파생값 갱신
				seg_len = np.linalg.norm(np.diff(f.P, axis=0), axis=1)
				f.length = float(seg_len.sum())
				f.s = np.r_[0.0, np.cumsum(seg_len)] / max(f.length, 1e-9)
				f.occl_frac = float(1.0 - f.sup.mean())
				f.support = float(f.a.mean())

	# ------------------------------------------------------------------ 통계
	def _summarize(self):
		rr, ww, aa = [], [], []
		for f in self.fibers:
			_xy, s, r = f.samples_on_bezier(1.0)
			rr.append(r)
			ww.append(np.ones_like(r))
			aa.append(f.tangent_angles())
		self.radii = (np.concatenate(rr) * self.scale) if rr else np.zeros(0)
		self.angles_deg = (np.degrees(np.concatenate(aa)) % 180.0) if aa else np.zeros(0)
		self.fiber_angles = np.array([np.degrees(f.mean_angle()) for f in self.fibers])
		self.total_len = float(sum(f.length for f in self.fibers)) * self.scale
		self.iou = self._resynth_iou()
		self.recovered_len = float(sum(f.length * f.occl_frac for f in self.fibers)) * self.scale
		self.ext_total = float(sum(f.ext_len for f in self.fibers)) * self.scale
		self.n_surface = int(sum(1 for f in self.fibers if f.surface))
		self.n_seg = int(sum(len(f.segs) for f in self.fibers))
		self.seg_per_fiber = (self.n_seg / len(self.fibers)) if self.fibers else 0.0

	def _resynth_iou(self):
		"""재합성 충실도: 복원한 Bézier 관들의 마스크 vs 원본 Otsu 마스크의 IoU.

		'제대로 재구성됐는가'를 눈대중이 아니라 하나의 수로 판정하려고 둔다. 파라미터를 바꿀 때
		이 값이 오르는지로 판단하면 되고, 논문에서도 재합성 검증 지표로 그대로 쓸 수 있다.
		(가려진 하층을 복원하면 우리 마스크가 원본보다 넓어지므로 IoU는 1이 되지 않는 게 정상이다.)
		"""
		J, I = self.shape
		ref = cv2.threshold(cv2.medianBlur(self.gray, 5), 0, 255,
							cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1] > 0
		mine = np.zeros((J, I), np.uint8)
		for f in self.fibers:
			xy, s, r = f.samples_on_bezier(0.7)
			if f.ext_len > 0:						# 테두리 연장(추측 구간)은 충실도 평가에서 제외
				lo = f.ext0 / max(f.length, 1e-9)
				hi = 1.0 - f.ext1 / max(f.length, 1e-9)
				m = (s >= lo) & (s <= hi)
				xy, r = xy[m], r[m]
			for (x, y), rv in zip(xy, r):
				cv2.circle(mine, (int(round(x)), int(round(y))), max(int(round(rv)), 1), 1, -1)
		mine = mine > 0
		if self.crop_bottom > 0:					# 정보바는 양쪽에서 제외
			ref[J - self.crop_bottom:, :] = False
			mine[J - self.crop_bottom:, :] = False
		inter = float(np.count_nonzero(ref & mine))
		union = float(np.count_nonzero(ref | mine))
		self.recall = inter / max(float(np.count_nonzero(ref)), 1.0)
		self.precision = inter / max(float(np.count_nonzero(mine)), 1.0)
		return inter / max(union, 1.0)

	def as_mballs(self, ds=1.0):
		"""_6_Stats(및 기존 2D/3D 렌더)가 소비할 수 있는 metaball 어댑터.

		Bézier 위를 1px 간격으로 샘플해 ball을 놓는다. 반지름은 r(s) 선형 모델 값이므로
		교차점에서 blob 내접원으로 부푸는 일이 없다(문제 3).
		"""
		mfs = []
		gray = self.gray.astype(np.float32)
		for f in self.fibers:
			xy, s, r = f.samples_on_bezier(ds)
			mf = MFiber(f.ID, None, None, None, None)
			mf.Color3f = f.color3f
			zz = 6.0 * f.z
			for (x, y), rv in zip(xy, r):
				mf.MBalls.append(MBall(int(round(y)), int(round(x)), zz, float(rv), f.color3f))
			mf.bz = f
			mfs.append(mf)
		return _MBallShim(mfs)

	# ------------------------------------------------------------- 3D 렌더링
	def add_to(self, renderer, group="Fibers"):
		renderer.remove_all_structures()
		renderer.remove_all_groups()
		root = renderer.create_group(group)
		for f in self.fibers:
			xy, s, r = f.samples_on_bezier(max(f.length / 40.0, 1.0))
			if len(xy) < 2:
				continue
			# metafiber 규약과 동일: node = (row, col, z)
			nodes = np.stack([xy[:, 1], xy[:, 0], np.full(len(xy), 6.0 * f.z)], axis=1)
			net = renderer.register_curve_network(name=f"bz_{f.ID}", nodes=nodes, edges="line",
												  color=f.color3f[::-1])
			net.set_radius(float(np.mean(r)), relative=False)
			try:					# 반지름이 위치에 따라 변하는 것을 그대로 보여준다
				net.add_scalar_quantity("radius", r, defined_on="nodes")
				net.set_node_radius_quantity("radius", autoscale=False)
			except Exception:
				pass
			net.add_to_group(root)

	# ------------------------------------------------------------- 2D 시각화
	def _render(self):
		J, I = self.shape
		gray_bgr = cv2.cvtColor(self.gray, cv2.COLOR_GRAY2BGR)

		# 1) 리프팅 응답을 방향으로 색칠 (hue=θ, value=지지도)
		hsv = np.zeros((J, I, 3), np.uint8)
		hsv[..., 0] = np.uint8(self.Karg * (179 // max(self.n_theta, 1)))
		hsv[..., 1] = 220
		hsv[..., 2] = _norm8(self.Amax)
		self.orient_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

		# 2) 관측 구간(초록) vs 가림 복원 구간(빨강)
		sup_bgr = cv2.cvtColor((self.gray * 0.4).astype(np.uint8), cv2.COLOR_GRAY2BGR)
		for f in self.fibers:
			for i in range(len(f.P) - 1):
				p0 = tuple(np.int32(np.round(f.P[i])))
				p1 = tuple(np.int32(np.round(f.P[i + 1])))
				if f.sup[i] and f.sup[i + 1]:
					cv2.line(sup_bgr, p0, p1, (90, 220, 90), 1)
				else:
					cv2.line(sup_bgr, p0, p1, (40, 40, 235), 2)
		self.support_bgr = sup_bgr

		# 3) Bézier 중심선 + 제어점
		bz = cv2.cvtColor((self.gray * 0.35).astype(np.uint8), cv2.COLOR_GRAY2BGR)
		for f in self.fibers:
			col = tuple(int(c * 255) for c in f.color3f)
			pl = np.int32(np.round(f.polyline()))
			cv2.polylines(bz, [pl], False, col, 1, cv2.LINE_AA)
			for C in f.segs:
				for cp in C:
					cv2.circle(bz, (int(round(cp[0])), int(round(cp[1]))), 2, (255, 255, 255), -1)
		self.bezier_bgr = bz

		# 4) 재합성(re-synthesis): 아래층부터 관을 채워 그린다 = painter's algorithm.
		#    원본 SEM과 눈으로 비교하는 검증 이미지. 겹치는 곳이 굵어지지 않는지도 여기서 보인다.
		synth = np.zeros((J, I, 3), np.uint8)
		for f in sorted(self.fibers, key=lambda x: x.z):
			shade = int(np.clip(90 + 150 * (f.z - self.z_lo) / max(self.z_hi - self.z_lo, 1e-9), 0, 255))
			xy, s, r = f.samples_on_bezier(0.7)
			for (x, y), rv in zip(xy, r):
				cv2.circle(synth, (int(round(x)), int(round(y))), max(int(round(rv)), 1),
						   (shade, shade, shade), -1)
		self.synth_bgr = synth

		# 5) 반지름 맵 (선형 모델 값)
		rad = np.zeros((J, I), np.float32)
		for f in self.fibers:
			xy, s, r = f.samples_on_bezier(0.7)
			for (x, y), rv in zip(xy, r):
				cv2.circle(rad, (int(round(x)), int(round(y))), 1, float(rv), -1)
		self.rad_bgr = cv2.applyColorMap(_norm8(rad), cv2.COLORMAP_JET)
		self.rad_bgr[rad <= 0] = 0

		# 6) 교차점의 over/under
		cx = gray_bgr.copy()
		for over, under, x, y in self.crossings:
			cv2.circle(cx, (int(round(x)), int(round(y))), 4, (40, 40, 235), 1)
			cv2.circle(cx, (int(round(x)), int(round(y))), 1, (60, 240, 240), -1)
		self.cross_bgr = cx
		self.layer_bgr = bz			# 색이 이미 층 z(jet)이므로 겸용

	# ------------------------------------------------------------------ 저장
	def save(self, dir):
		os.makedirs(dir, exist_ok=True)
		cls = self.__class__.__name__
		for name in ("orient_bgr", "support_bgr", "bezier_bgr", "synth_bgr", "rad_bgr", "cross_bgr"):
			cv2.imwrite(dir + f"{cls}_{name}.png", getattr(self, name))
		cv2.imwrite(dir + f"{cls}_Amax.png", _norm8(self.Amax))

		with open(dir + f"{cls}_fibers.csv", "w", newline="") as fp:
			w = csv.writer(fp)
			w.writerow(["fiber_id", "n_seg", f"length_{self.unit}", f"r0_{self.unit}", f"r1_{self.unit}",
						"mean_angle_deg", "occluded_frac", "support", "layer_z", "layer_idx",
						"surface", "bright", f"ext_{self.unit}"])
			for f in self.fibers:
				w.writerow([f.ID, len(f.segs), round(f.length * self.scale, 2),
							round(f.r0 * self.scale, 3), round(f.r1 * self.scale, 3),
							round(np.degrees(f.mean_angle()), 2), round(f.occl_frac, 3),
							round(f.support, 5), round(f.z, 3), f.layer,
							int(f.surface), round(f.bright, 1), round(f.ext_len * self.scale, 2)])

		with open(dir + f"{cls}_control_points.csv", "w", newline="") as fp:
			w = csv.writer(fp)
			w.writerow(["fiber_id", "seg", "P0x", "P0y", "P1x", "P1y", "P2x", "P2y", "P3x", "P3y"])
			for f in self.fibers:
				for si, C in enumerate(f.segs):
					w.writerow([f.ID, si] + [round(float(v), 2) for v in C.reshape(-1)])

		with open(dir + f"{cls}_crossings.csv", "w", newline="") as fp:
			w = csv.writer(fp)
			w.writerow(["over_fiber", "under_fiber", "x", "y"])
			for o, u, x, y in self.crossings:
				w.writerow([o, u, round(x, 1), round(y, 1)])

		self._hist(dir + f"{cls}_radius.png", self.radii,
				   "Radius distribution (Bezier, arclength-sampled)", f"radius ({self.unit})", 30)
		self._hist(dir + f"{cls}_orientation.png", self.angles_deg,
				   "Orientation (arclength-weighted tangent)", "angle (deg)", 18)

	def _hist(self, path, values, title, xlabel, bins):
		fig, ax = plt.subplots(figsize=(5, 3.5))
		if len(values) > 0:
			ax.hist(values, bins=bins, color="#1C97C3", edgecolor="black")
		ax.set_title(title)
		ax.set_xlabel(xlabel)
		ax.set_ylabel("count")
		fig.tight_layout()
		fig.savefig(path, dpi=120)
		plt.close(fig)

	def __str__(self):
		if not self.fibers:
			return "[Bezier3D] 검출된 섬유 없음 (sensitivity를 낮춰 보세요)"
		occ = np.array([f.occl_frac for f in self.fibers])
		return ("[Bezier3D] seed=%d  fiber=%d(표면 %d)  Bezier조각=%d(평균 %.2f개/섬유)  총길이=%.0f%s\n"
				"           가림복원=%.0f%s (%.1f%%)  테두리연장=%.0f%s  교차=%d  층z=[%.2f,%.2f]\n"
				"           반지름 mean=%.2f%s  테이퍼|r1-r0| 평균=%.2f%s\n"
				"           재합성 IoU=%.3f (recall=%.3f precision=%.3f)"
				% (self.n_seeds, len(self.fibers), self.n_surface, self.n_seg, self.seg_per_fiber,
				   self.total_len, self.unit, self.recovered_len, self.unit,
				   100.0 * occ.mean(), self.ext_total, self.unit,
				   len(self.crossings), self.z_lo, self.z_hi,
				   float(self.radii.mean()) if len(self.radii) else 0.0, self.unit,
				   float(np.mean([abs(f.r1 - f.r0) for f in self.fibers])) * self.scale, self.unit,
				   self.iou, self.recall, self.precision))
