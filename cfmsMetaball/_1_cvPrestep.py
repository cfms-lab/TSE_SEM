import cv2
import numpy as np
from skimage.morphology import skeletonize

class _1_CVPre():
	def __init__(self, img0, thres_min, thres_max):
		(J,I)	=	img0.shape[0:2]
		self.blank = np.zeros( (J,I), dtype=np.uint8)

		self.gray 	= G = cv2.cvtColor( img0, cv2.COLOR_BGR2GRAY)	# to gray. 내부적으로는 gray(np.uint8)를, 렌더링은 bgr로 출력한다.
		self.hist		=	H = cv2.equalizeHist(G)

		self.blur		= B = cv2.medianBlur(	H, 5)
		self.thres 	= T = cv2.threshold( B,	thres_min, thres_max, cv2.THRESH_BINARY)[1]				#	(3) thresholding.

		self.skel_bool = skeletonize(T.astype(bool) )
		self.skeleton = (self.skel_bool * 255).astype(np.uint8)	#  Skeletonizing

		self.canny_edge		= cv2.Canny( T, 0, 150)					#  Canny Edge

		sobelx 	= cv2.Sobel(B, cv2.CV_64F, 1, 0, ksize=3)  # Horizontal edges
		sobely 	= cv2.Sobel(B, cv2.CV_64F, 0, 1, ksize=3)  # Vertical edges
		self.sobel_edge	= S = cv2.convertScaleAbs(cv2.magnitude(sobelx, sobely))

		# 고정 임계값(>=100)은 대비가 다른 SEM마다 과/미절단을 일으킴.
		# Sobel magnitude에 Otsu를 적용해 이미지별로 edge 임계값을 자동 결정한다.
		self.sobel_thres, self.sobel_mask = cv2.threshold( S, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

		self.dist0 				= cv2.distanceTransform( T,cv2.DIST_L2,3) # biggest watershed를 찾기 위해 임시로 필요함.
		self.T_masked = T.copy()
		self.T_masked[self.sobel_mask > 0] = 0
		self.T_masked = cv2.threshold( self.T_masked,	100, 255, cv2.THRESH_BINARY)[1]
		self.dist_masked 	= cv2.distanceTransform( self.T_masked,cv2.DIST_L2,3) # biggest watershed를 찾기 위해 임시로 필요함.


	def save(self, dir):
		for f_id, f_name in enumerate( (
    		'gray', 'hist', 'blur', 'thres', 'skeleton',
      	'canny_edge', 'sobel_edge', 'sobel_mask',
       	'dist0', 'T_masked', 'dist_masked')):
			cv2.imwrite(dir + f"{self.__class__.__name__}{f_id}_{f_name}.png", getattr(self, f_name))


