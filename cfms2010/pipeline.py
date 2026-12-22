"""2010년 방법 재현 파이프라인.

원본 대응(SEM_MetaBall3D_OpenCV):
  Button1  cvEqualizeHist                         → equalize
  Button2  cvSmooth(GAUSSIAN,5)                    → smooth
  Button4  cvThreshold(100)                        → binary
  Button8  cvCanny(250,251)+dilate/erode           → edge(=flood-fill 벽)
  Button10 SegmentBinaryMap((bin==255)&(edge==0))  → flood-fill 그룹
  Button11 그룹별: Lee skeleton → GetMetaBalls2     → metaball
            CheckCirclePointsHaveSameColor          → 반지름=최대 내접원
            (Radius>5 && dist>=R*0.3)               → 밀도 필터
            DetermineMetaBallHeights                → z=밝기 중심화·스케일
            GetTotalOrientation                     → θ=atan(dY/dX)+90, radius*len 가중
  Pore     binary 반전 → skeleton → metaball         → 기공(지름=2R)
  Report   radius/orientation/pore, nm=px*scale*1000
"""
import os
import csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize

# 원본 상수
GAUSS_KSIZE = 5          # Button2
THRES_BIN = 100          # Button4
CANNY_LO, CANNY_HI = 250, 251   # Button8
MIN_GROUP_PX = 20        # CopyGroupPixelsTo: _nPixelFilled < 20 → skip
META_DENSITY = 0.3       # fMetaBallDensity
MIN_BALL_RADIUS = 5      # GetMetaBalls2: Radius>5 라야 추가
FIBER_Z_SCALE = -1.0     # FiberZScalingFactor
RADIUS_STAT_MIN = 2      # GetTotalOrientation: iRadius>2 만 반지름 통계
ORIENT_BINS = 180        # 0~179도

_NEI8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class Ball:
	__slots__ = ("X", "Y", "Z", "R", "line")
	def __init__(self, X, Y, R, line):
		self.X = X; self.Y = Y; self.R = R; self.Z = 0.0; self.line = line


def _trace_line(pix_set):
	# 한 호(분기점 제거 후 단순경로)를 tip부터 순서대로.
	tip = None
	for p in pix_set:
		c = sum((p[0] + dr, p[1] + dc) in pix_set for dr, dc in _NEI8)
		if c <= 1:
			tip = p; break
	if tip is None:
		tip = next(iter(pix_set))
	path = [tip]; visited = {tip}; cur = tip
	while True:
		nxt = None
		for dr, dc in _NEI8:
			q = (cur[0] + dr, cur[1] + dc)
			if q in pix_set and q not in visited:
				nxt = q; break
		if nxt is None:
			break
		path.append(nxt); visited.add(nxt); cur = nxt
	return path


class Metaball2010():
	def __init__(self, img0, nm_per_px=None, use_visible_filter=True):
		self.nm_per_px = nm_per_px
		self.unit = "nm" if nm_per_px else "px"
		self.scale = float(nm_per_px) if nm_per_px else 1.0
		self.use_visible_filter = use_visible_filter

		gray = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY) if img0.ndim == 3 else img0.copy()
		self.gray = gray
		self.equalize = cv2.equalizeHist(gray)                                  # Button1
		self.smooth = cv2.GaussianBlur(self.equalize, (GAUSS_KSIZE, GAUSS_KSIZE), 0)  # Button2
		self.binary = cv2.threshold(self.smooth, THRES_BIN, 255, cv2.THRESH_BINARY)[1]  # Button4
		self.edge = self._canny_walls(self.equalize)                           # Button8
		self.groups, self.n_groups = self._floodfill_groups(self.binary, self.edge)  # Button10

		self.balls = self._make_grouped_metaballs(self.binary, self.groups)    # Button11
		self._determine_heights(self.equalize)                                 # DetermineMetaBallHeights
		self.metaball_bgr = self._draw_balls(self.balls, gray)

		# 통계
		self.radii, self.angles, self.angle_w = self._radius_orientation(self.balls)
		self.pore_radii, self.pore_skeleton = self._pore_sizes(self.binary)
		self.volume_fraction = float((self.binary > 0).mean())                 # 2D 면적분율(근사)
		self.summary = self._summarize()

	# ---------- Button8: Canny 벽 ----------
	def _canny_walls(self, eq):
		e = cv2.Canny(eq, CANNY_LO, CANNY_HI, apertureSize=3)
		e = cv2.threshold(e, 100, 255, cv2.THRESH_BINARY)[1]
		e = cv2.dilate(e, None, iterations=2)
		e = cv2.erode(e, None, iterations=2)
		e = cv2.dilate(e, None, iterations=1)   # 벽이 끊기지 않도록(원본 말미 dilate)
		return e

	# ---------- Button10: flood-fill 그룹화 ----------
	def _floodfill_groups(self, binary, edge):
		# (binary==255) & (edge==0) 만 그룹 후보. edge=벽. 4-연결로 라벨링.
		mask = ((binary == 255) & (edge == 0)).astype(np.uint8)
		n_lab, labels = cv2.connectedComponents(mask, connectivity=4)
		# 20px 미만 그룹 제거
		keep = np.zeros(n_lab, dtype=bool)
		counts = np.bincount(labels.ravel(), minlength=n_lab)
		for lab in range(1, n_lab):
			keep[lab] = counts[lab] >= MIN_GROUP_PX
		out = np.where(keep[labels], labels, 0)
		return out, int(keep.sum())

	# ---------- Button11: 그룹별 metaball ----------
	def _make_grouped_metaballs(self, binary, groups):
		balls = []
		line_id = 0
		for lab in range(1, int(groups.max()) + 1):
			gmask = (groups == lab)
			if gmask.sum() < MIN_GROUP_PX:
				continue
			gbin = np.uint8(gmask) * 255
			# 그룹 내 최대 내접원 반지름 = group binary의 distance transform
			dist = cv2.distanceTransform(gbin, cv2.DIST_L2, 5)
			# 그룹 skeleton (Lee)
			sk = skeletonize(gmask, method="lee")
			# skeleton을 (분기점 제거→)호 단위 순서경로로 분해
			for path in self._skeleton_lines(sk):
				balls += self._balls_along_line(path, dist, line_id)
				line_id += 1
		return balls

	def _skeleton_lines(self, sk):
		k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)
		deg = cv2.filter2D(sk.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT)
		deg[~sk] = 0
		arcs = (sk & ~(sk & (deg >= 3))).astype(np.uint8)
		n_lab, labels = cv2.connectedComponents(arcs, connectivity=8)
		lines = []
		for lab in range(1, n_lab):
			pts = np.argwhere(labels == lab)
			if len(pts) < 2:
				continue
			lines.append(_trace_line(set(map(tuple, pts.tolist()))))
		return lines

	def _balls_along_line(self, path, dist, line_id):
		# 원본 GetMetaBalls2의 밀도 필터: Radius>5 && 이전 ball과 거리>=bigR*0.3.
		out = []
		last = None
		for idx, (r, c) in enumerate(path):
			R = float(dist[r, c])
			if idx == 0:                         # 라인 첫 ball은 무조건
				out.append(Ball(c, r, R, line_id)); last = (c, r, R)
				continue
			if R <= MIN_BALL_RADIUS:
				continue
			d = np.hypot(c - last[0], r - last[1])
			bigR = max(R, last[2])
			if d >= bigR * META_DENSITY:
				out.append(Ball(c, r, R, line_id)); last = (c, r, R)
		return out

	# ---------- DetermineMetaBallHeights: z=밝기 ----------
	def _determine_heights(self, eq):
		if not self.balls:
			return
		std = float(np.std(eq))
		raw = np.array([self._ball_color_avg(b, eq) for b in self.balls], dtype=np.float64)
		mean_all = float(raw.mean()) if raw.size else 1.0
		if mean_all == 0:
			mean_all = 1.0
		for b, z0 in zip(self.balls, raw):
			b.Z = float((z0 - mean_all) * FIBER_Z_SCALE * std / mean_all)

	def _ball_color_avg(self, b, eq):
		mask = np.zeros(eq.shape, np.uint8)
		cv2.circle(mask, (b.X, b.Y), max(int(b.R), 1), 255, -1)
		return cv2.mean(eq, mask=mask)[0]

	# ---------- 통계: 반지름 + 배향 ----------
	def _radius_orientation(self, balls):
		# 원본 GetTotalOrientation: visible(긴 라인) 필터 후, 이웃 ball 변위로 각도.
		visible = self._visible_set(balls)
		# 라인별로 순서가 유지되도록 그룹핑
		by_line = {}
		for i, b in enumerate(balls):
			by_line.setdefault(b.line, []).append(i)

		radii, angles, weights = [], [], []
		for line, idxs in by_line.items():
			for k in range(len(idxs)):
				i = idxs[k]
				b = balls[i]
				if visible[i] and b.R > RADIUS_STAT_MIN:
					radii.append(b.R * self.scale)
				if k + 1 < len(idxs):
					nb = balls[idxs[k + 1]]
					dX = nb.X - b.X; dY = nb.Y - b.Y
					dist = np.hypot(dX, dY)
					if dX != 0:
						theta = np.degrees(np.arctan(dY / dX)) + 90.0
					else:
						theta = 90.0 if dY != 0 else None
					if theta is not None and visible[i]:
						angles.append(float(np.clip(theta, 0, 179)))
						weights.append(b.R * dist)        # radius*length 가중
		return np.array(radii), np.array(angles), np.array(weights)

	def _visible_set(self, balls):
		if not balls:
			return np.array([], dtype=bool)
		if not self.use_visible_filter:
			return np.ones(len(balls), dtype=bool)
		# 라인 길이(ball 수)가 mean+std 보다 긴 라인만 visible (원본 GetMaxRadius..의 bVisible)
		lens = {}
		for b in balls:
			lens[b.line] = lens.get(b.line, 0) + 1
		vals = np.array(list(lens.values()), float)
		thr = vals.mean() + vals.std()
		good = {ln for ln, v in lens.items() if v > thr}
		return np.array([b.line in good for b in balls], dtype=bool)

	# ---------- 기공 ----------
	def _pore_sizes(self, binary):
		inv = cv2.bitwise_not(binary)            # 섬유=0, 기공=255
		dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
		medial = skeletonize(inv > 0)
		pr = dist[medial]
		pr = pr[pr > RADIUS_STAT_MIN]
		return pr.astype(np.float64) * self.scale, np.uint8(medial) * 255

	# ---------- 시각화 ----------
	def _draw_balls(self, balls, gray):
		bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
		rng = np.random.default_rng(0)
		colors = {}
		for b in balls:
			if b.line not in colors:
				colors[b.line] = tuple(int(x) for x in rng.integers(60, 255, 3))
			cv2.circle(bgr, (b.X, b.Y), max(int(b.R), 1), colors[b.line], 1)
		return bgr

	def _summarize(self):
		def st(v, w=None):
			v = np.asarray(v, float)
			if v.size == 0:
				return dict(count=0, mean=0.0, std=0.0, min=0.0, max=0.0)
			if w is None:
				m = float(v.mean()); s = float(v.std())
			else:
				w = np.asarray(w, float); ws = w.sum()
				m = float((v * w).sum() / ws) if ws > 0 else float(v.mean())
				s = float(np.sqrt((w * (v - m) ** 2).sum() / ws)) if ws > 0 else float(v.std())
			return dict(count=int(v.size), mean=m, std=s, min=float(v.min()), max=float(v.max()))
		return {
			"radius": st(self.radii),
			"orientation": st(self.angles, self.angle_w),
			"pore_diameter": st(self.pore_radii * 2.0),   # 원본: 기공은 지름(2R)
		}

	# ---------- 저장 ----------
	def save(self, out_dir):
		os.makedirs(out_dir, exist_ok=True)
		imgs = {
			"01_equalize": self.equalize, "02_smooth": self.smooth,
			"03_binary": self.binary, "04_edge": self.edge,
			"05_groups": self._colorize_labels(self.groups),
			"06_metaballs": self.metaball_bgr, "07_pore_skeleton": self.pore_skeleton,
		}
		for name, im in imgs.items():
			cv2.imwrite(os.path.join(out_dir, f"m2010_{name}.png"), im)

		self._hist(out_dir, "radius", self.radii, f"Radius distribution ({self.unit})", f"radius ({self.unit})")
		self._hist(out_dir, "orientation", self.angles, "Fiber orientation (radius*len weighted)",
				   "angle (deg)", weights=self.angle_w, bins=ORIENT_BINS // 10)
		self._hist(out_dir, "pore", self.pore_radii * 2.0, f"Pore diameter ({self.unit})",
				   f"pore diameter ({self.unit})")

		with open(os.path.join(out_dir, "m2010_summary.csv"), "w", newline="") as fp:
			w = csv.writer(fp)
			w.writerow(["metric", "count", "mean", "std", "min", "max", "unit"])
			for k, s in self.summary.items():
				u = "deg" if k == "orientation" else self.unit
				w.writerow([k, s["count"], round(s["mean"], 3), round(s["std"], 3),
							round(s["min"], 3), round(s["max"], 3), u])
			w.writerow(["volume_fraction_2D(%)", "", round(self.volume_fraction * 100, 2)])
			w.writerow(["n_groups", self.n_groups])
			w.writerow(["n_balls", len(self.balls)])

	def _colorize_labels(self, labels):
		disp = np.zeros((*labels.shape, 3), np.uint8)
		if labels.max() > 0:
			norm = np.uint8(labels * 255.0 / labels.max())
			disp = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
			disp[labels == 0] = 0
		return disp

	def _hist(self, out_dir, name, values, title, xlabel, weights=None, bins=30):
		fig, ax = plt.subplots(figsize=(5, 3.5))
		if len(values) > 0:
			ax.hist(values, bins=bins, weights=weights, color="#E3014D", edgecolor="black")
		ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("count")
		fig.tight_layout()
		fig.savefig(os.path.join(out_dir, f"m2010_hist_{name}.png"), dpi=120)
		plt.close(fig)

	def __str__(self):
		lines = ["[Metaball2010] unit=%s groups=%d balls=%d vol.frac(2D)=%.1f%%"
				 % (self.unit, self.n_groups, len(self.balls), self.volume_fraction * 100)]
		for k, s in self.summary.items():
			u = "deg" if k == "orientation" else self.unit
			lines.append("  %-14s n=%-5d mean=%8.3f std=%8.3f [%.2f, %.2f] %s"
						 % (k, s["count"], s["mean"], s["std"], s["min"], s["max"], u))
		return "\n".join(lines)
