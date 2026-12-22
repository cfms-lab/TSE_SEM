import cv2 as cv
import numpy as np
from recordtype import recordtype
from scipy.interpolate import splprep, BSpline

MBall = recordtype('mball', 'X Y Z R Color3f')

def get_circle_avg(grayMap, X, Y, R):
	# 호출부 규약: X=row, Y=col. cv.circle 중심은 (x,y)=(col,row)=(Y,X)여야 한다.
	# 이전엔 (X,Y)로 그려 대각선 전치된 위치의 밝기를 샘플링하던 버그였음. paint()와 동일하게 (Y,X) 사용.
	mask = np.zeros_like(grayMap)
	cv.circle(mask, (Y,X), max(R,1), 255, -1) # -1 fills the circle
	# 원 내부 픽셀만 평균낸다. (cv.mean의 mask). 이전엔 np.average가 원 바깥의 0까지 포함해
	# Z가 (원 내부 합)/(전체 픽셀수)로 희석되어 깊이값이 무의미했음.
	return np.float32(cv.mean(grayMap, mask=mask)[0])

def get_max_freq_avg(arr): # https://www.google.com/search?q=numpy+average+of+most+frequency&oq=numpy+average+of+most+frequency&gs_lcrp=EgZjaHJvbWUyBggAEEUYOTIJCAEQIRgKGKAB0gEINzQxM2owajeoAgCwAgA&sourceid=chrome&ie=UTF-8
	unique_values, counts = np.unique(arr, return_counts=True)
	max_frequency = np.max(counts)
	most_frequent_values = unique_values[counts == max_frequency]
	average_of_most_frequent = np.mean(most_frequent_values)
	return average_of_most_frequent.item()

def normalize(x):
	from sklearn.preprocessing import normalize
	return x / np.linalg.norm(x)

def pt_to_plane_dist(point, plane_point, plane_normal):
	vec = np.subtract(point, plane_point).flatten()
	vec = normalize(vec)
	return np.dot( plane_normal, vec)

def get_regression(xyzr, BSpline_degree):
	x = np.array(xyzr[:,0])
	y = np.array(xyzr[:,1])
	z = np.array(xyzr[:,2])
	r = np.array(xyzr[:,3])
	tck, U 	 	= splprep([x,y,z,r], k=BSpline_degree, s=0)
	_t, _c, _k = tck
	_c1 = np.asarray(_c)
	new_U 	 	= np.linspace(U.min(), U.max(), max(int(len(U)/10), 10)) # 원래 점 갯수를 1/10정도로 줄인다
	bspline  	= BSpline( _t, _c1.T, _k)
	new_xyzr	= bspline(new_U)
	return new_xyzr

def get_l2l_angle( a1 : float, hough_line_theta : float) -> float: #m1, m2는 직선의 기울기.
  #https://www.google.com/search?q=intersection+angle+of+two+lines&oq=&gs_lcrp=EgZjaHJvbWUqDAgDECMYJxjqAhiMBDISCAAQIxgnGOoCGIAEGIwEGIoFMhIIARAjGCcY6gIYgAQYjAQYigUyEggCECMYJxjqAhiABBiMBBiKBTIMCAMQIxgnGOoCGIwEMgwIBBAjGCcY6gIYjAQyDAgFECMYJxjqAhiMBDIGCAYQRRhA0gELMjAwNDMxNWowajmoAgawAgHxBWYdOiYqNTtG&sourceid=chrome&ie=UTF-8

	a2 = np.tan(hough_line_theta)

	theta1 = np.arctan(a1)
	#if abs(a1) < 1e-5:
	#	theta1 = np.pi * 0.5

	if abs(a1 * a2 +1.) < 1e-5:#서로 수직 인경우
		return np.pi * 0.5
	elif abs(theta1 - hough_line_theta) < 1e-5:#평행한 경우
		return 0.
	#else
	value = np.abs((a1-a2) / (1 + a1 * a2))
	angle = np.arctan(value)# [0, pi/2]
	return min( angle, np.pi-angle) #예각/둔각 중에 작은 것을 반환

def get_eigenvector(np_pts):
	if len(np_pts) <=1: return np.array([1., 1.])
	mean_point = np.mean(np_pts, axis=0)
	centered_points = np_pts - mean_point
	covariance_matrix = np.cov(centered_points, rowvar=False)
	eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix) # 대칭 공분산 → eigh
	return eigenvectors[:, int(np.argmax(eigenvalues))] # 고유벡터는 '열'. 이전엔 행을 반환하던 버그였음

class MFiber():
	def __init__(self,  ID, blurMap, distMap, bgrMap, wshed):
		self.ID = ID
		self.MBalls = []
		if wshed is not None:
			for pxl in wshed:
				X,Y 		= int(pxl[1]), int(pxl[0]) #이거 왜 XY 순서가 반대인가.
				R 			= int(distMap[X,Y].item())
				Z   		= get_circle_avg(blurMap, X,Y, R)
				Color3f = bgrMap[X,Y][0:3] / 255
				self.MBalls.append( MBall(X, Y, Z, R, Color3f))
			self.Color3f = self.MBalls[0].Color3f

	def paint(self, grayMap, bgrMap, new_R = None):#2D rendering
		if grayMap is not None:
			for b in self.MBalls:
				grayMap[b.X,b.Y] = 255

		if bgrMap is not None:
			for b in self.MBalls:
				if new_R is None:
					cv.circle( bgrMap, (b.Y, b.X),   b.R, b.Color3f * 255., thickness=0)#이거 왜 XY 순서가 반대인가.
				else:
					cv.circle( bgrMap, (b.Y, b.X), new_R, b.Color3f * 255., thickness=0)#이거 왜 XY 순서가 반대인가.

	def reduce_balls(self):
		BSpline_degree = 2 #2차 b-spline으로 regression
		if len(self.MBalls) <= BSpline_degree:	return None, None

		#렌더링 부하를 줄이기 위해 B-sline interpolation을 이용.
		xyzr = np.zeros( (0,4), dtype=np.float32)#좌표가 256을 넘으면 uint8에서 wrap-around되므로 float32로.
		for b in self.MBalls:
			xyzr = np.append( xyzr, np.array([[b.X, b.Y, b.Z, b.R]]).astype(np.float32),axis=0)

		new_xyzr 			= get_regression(xyzr, BSpline_degree) # xyz는 2차 베지어로 하고,
		new_xyzr[:,3] = get_regression(xyzr, 1)[:,3]#반지름은 1차베지어로 처리.

		#r_avg = np.average(new_xyzr[:,3]).item()
		r_avg  = get_max_freq_avg(xyzr[:,3])
		if r_avg<1.: return None, None

		return (new_xyzr, r_avg)

	def add_to(self, renderer):#3D rendering
		new_xyzr, r_avg = self.reduce_balls()
		if new_xyzr is None: return None

		#polyscope 화면에 등록
		self.ps_fiber = renderer.register_curve_network(
			name  		= f"fiber_{self.ID}",
			nodes 		= new_xyzr[:,0:3],
			edges 		= 'line',
			color 		= self.Color3f[::-1] #polyscope는 색상값이 [0~1] 범위임.
		)
		self.ps_fiber.set_radius(r_avg, relative=False)
		#self.ps_fiber.add_scalar_quantity(			f"radii{self.ID}", new_xyzr[:,3])
		#self.ps_fiber.set_node_radius_quantity(	f"radii{self.ID}", autoscale=False)

		return self.ps_fiber

	def get_avg_dir(self):#y=ax+B 형태로 regressio한다.
		xy = np.zeros( (0,2), dtype=np.float32)
		for b in self.MBalls:
			# (x,y)=(col,row)=(b.Y,b.X)로 쌓아야 아래 Hough 직선방향(h_dir)과 좌표계가 일치한다.
			xy = np.append( xy, np.array([[b.Y, b.X]]).astype(np.float32),axis=0)
		e_vec = get_eigenvector(xy)
		return e_vec

	def get_nearest_line_ID(self, h_lines):#ToDo: 수직/ 수평을 구분해야 한다.
		nH = len(h_lines)
		ball_dir = self.get_avg_dir()
		dots = np.zeros( nH)
		h_dir = np.zeros(2,dtype=np.float32)
		h_coeff = 0.

		for h_id, h_l in enumerate(h_lines):
			x1,y1,x2,y2 = tuple(h_l)
			if x1 == x2:
				h_dir = np.array([0., 1.])
			else:
				h_coeff = (y2-y1) / (x2-x1) #기울기
				h_dir		= normalize(np.array([1., h_coeff])) # 직선 방향을 dir로 하자.
			dots[h_id] = np.abs(np.dot( ball_dir, h_dir))
		return np.argmax( dots) # 평행 == 두 line의 dot이 +1/-1이 되는 경우.

	def set_color(self, color3f):
		self.Color3f = color3f
		for b in self.MBalls:
			b.Color3f = color3f
