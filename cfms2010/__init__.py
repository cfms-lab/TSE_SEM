"""cfms2010 — 2010년 TRJ Metaball 논문(SEM_MetaBall3D_OpenCV, C++ Builder) 방법의 충실한 파이썬 재현.

2025년 버전(cfmsMetaball)과의 비교 기준선(baseline)으로 사용한다.
원본 C++의 처리 순서/파라미터를 그대로 옮겨, 2025년 개선점을 정량적으로 보이기 위함.
"""
from .pipeline import Metaball2010

__all__ = ["Metaball2010"]
