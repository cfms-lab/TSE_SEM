import csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")  # GUI 없이(headless) PNG로만 저장
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize


def _principal_angle_deg(xy):
	# PCA 주축 방향의 각도[0,180). np.linalg.eig의 고유벡터는 '열'이므로 eigh로 정확히 뽑는다.
	if len(xy) < 2:
		return None
	xy = xy - xy.mean(axis=0)
	cov = np.cov(xy, rowvar=False)
	evals, evecs = np.linalg.eigh(cov)
	v = evecs[:, int(np.argmax(evals))]
	return float(np.degrees(np.arctan2(v[1], v[0])) % 180.0)


def _weighted_stats(values, weights=None):
	values = np.asarray(values, dtype=np.float64)
	if values.size == 0:
		return dict(count=0, mean=0.0, std=0.0, min=0.0, max=0.0)
	if weights is None:
		weights = np.ones_like(values)
	weights = np.asarray(weights, dtype=np.float64)
	w_sum = weights.sum()
	mean = float((values * weights).sum() / w_sum) if w_sum > 0 else float(values.mean())
	var = float((weights * (values - mean) ** 2).sum() / w_sum) if w_sum > 0 else float(values.var())
	return dict(count=int(values.size), mean=mean, std=float(np.sqrt(var)),
				min=float(values.min()), max=float(values.max()))


class _6_Stats():
	"""metaball/기공 정보로부터 반지름·배향·기공 분포를 정량화한다.

	nm_per_px: 픽셀→나노미터 환산계수(예: 2010년 논문은 1um=84px → 1000/84≈11.9).
	           None이면 모든 길이를 픽셀 단위로 보고한다.
	"""
	def __init__(self, CVpre, MBALL, nm_per_px=None):
		self.nm_per_px = nm_per_px
		self.unit = "nm" if nm_per_px else "px"
		self.scale = float(nm_per_px) if nm_per_px else 1.0

		self.radii = self._collect_radii(MBALL) * self.scale          # 모든 ball 반지름
		self.angles, self.angle_w = self._collect_orientations(MBALL) # fiber별 배향각/가중치
		self.pore_radii = self._collect_pores(CVpre) * self.scale     # 기공 반지름

		self.summary = {
			"radius":      _weighted_stats(self.radii),
			"orientation": _weighted_stats(self.angles, self.angle_w),
			"pore_radius": _weighted_stats(self.pore_radii),
		}

	def _collect_radii(self, MBALL):
		r = [b.R for f in MBALL.MFibers for b in f.MBalls if b.R > 0]
		return np.asarray(r, dtype=np.float64)

	def _collect_orientations(self, MBALL):
		# 2010년 eq.(5): 한 fiber의 평균 배향각을 ball 반지름 합으로 가중한다.
		angles, weights = [], []
		for f in MBALL.MFibers:
			if len(f.MBalls) < 2:
				continue
			# b.X=row, b.Y=col. 각도를 수평축(+x=col) 기준으로 재려면 (x,y)=(col,row)로 쌓는다.
			xy = np.asarray([[b.Y, b.X] for b in f.MBalls], dtype=np.float64)
			ang = _principal_angle_deg(xy)
			if ang is None:
				continue
			w = float(sum(max(b.R, 1) for b in f.MBalls))
			angles.append(ang)
			weights.append(w)
		return np.asarray(angles, dtype=np.float64), np.asarray(weights, dtype=np.float64)

	def _collect_pores(self, CVpre):
		# 2010년 방식: threshold 영상을 반전(섬유=0, 기공=255)하고 기공의 내접원 반지름을 모은다.
		inv = cv2.bitwise_not(CVpre.thres)
		dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
		medial = skeletonize(inv.astype(bool))   # 기공 영역의 medial axis = 내접원 중심
		pr = dist[medial]
		return pr[pr > 0].astype(np.float64)

	def _hist_png(self, dir, fname, values, title, xlabel, weights=None, bins=30):
		fig, ax = plt.subplots(figsize=(5, 3.5))
		if len(values) > 0:
			ax.hist(values, bins=bins, weights=weights, color="#1C97C3", edgecolor="black")
		ax.set_title(title)
		ax.set_xlabel(xlabel)
		ax.set_ylabel("count")
		fig.tight_layout()
		fig.savefig(dir + fname, dpi=120)
		plt.close(fig)

	def save(self, dir):
		# 1) 원시값 CSV
		with open(dir + f"{self.__class__.__name__}_raw.csv", "w", newline="") as fp:
			w = csv.writer(fp)
			w.writerow([f"radius_{self.unit}"] + list(np.round(self.radii, 3)))
			w.writerow(["orientation_deg"] + list(np.round(self.angles, 3)))
			w.writerow(["orientation_weight"] + list(np.round(self.angle_w, 3)))
			w.writerow([f"pore_radius_{self.unit}"] + list(np.round(self.pore_radii, 3)))

		# 2) 요약 통계 CSV
		with open(dir + f"{self.__class__.__name__}_summary.csv", "w", newline="") as fp:
			w = csv.writer(fp)
			w.writerow(["metric", "count", "mean", "std", "min", "max", "unit"])
			for key, s in self.summary.items():
				unit = "deg" if key == "orientation" else self.unit
				w.writerow([key, s["count"], round(s["mean"], 3), round(s["std"], 3),
							round(s["min"], 3), round(s["max"], 3), unit])

		# 3) 히스토그램 PNG
		self._hist_png(dir, f"{self.__class__.__name__}_radius.png", self.radii,
					   "Radius distribution", f"radius ({self.unit})")
		self._hist_png(dir, f"{self.__class__.__name__}_orientation.png", self.angles,
					   "Fiber orientation (radius-weighted)", "angle (deg)",
					   weights=self.angle_w, bins=18)
		self._hist_png(dir, f"{self.__class__.__name__}_pore.png", self.pore_radii,
					   "Pore radius distribution", f"pore radius ({self.unit})")

	def __str__(self):
		lines = ["[Stats] (unit=%s)" % self.unit]
		for key, s in self.summary.items():
			u = "deg" if key == "orientation" else self.unit
			lines.append("  %-12s n=%-5d mean=%8.3f std=%8.3f [%.2f, %.2f] %s"
						 % (key, s["count"], s["mean"], s["std"], s["min"], s["max"], u))
		return "\n".join(lines)
