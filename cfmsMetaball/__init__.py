import cv2 as cv
import numpy as np
from copy import copy

WatershedColors =[
		'#000000',		'#E3014D',		'#564687',		'#96A105',		'#518A17',
  	'#15654A',		'#1C97C3',		'#072A60',		'#EC8600',		'#F97800',
   	'#100774',		'#450074',		'#B30022',		'#08468F',		'#165250',
	]
nWatershedColor = len(WatershedColors)

def hex_to_bgr(hex_color):
	hex_color = hex_color.lstrip('#')  # Remove '#' if present
	r = int(hex_color[0:2], 16)
	g = int(hex_color[2:4], 16)
	b = int(hex_color[4:6], 16)
	return [b, g, r]

def pxl_to_color(pxl):
  return hex_to_bgr( WatershedColors[ max(pxl % nWatershedColor,0)] )

def get_wshed_color(i):
  return hex_to_bgr( WatershedColors[ max( i % nWatershedColor,0)] )
