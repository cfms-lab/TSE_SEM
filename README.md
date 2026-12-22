# TSE_SEM

SEM 섬유 영상 정량화 연구의 공개 코드. 지금은 첫 논문(Bézier)의 코드와 팬텀이 들어 있다.

## Bézier 논문

방향 리프팅과 3차 Bézier 곡선을 이용한 SEM 나노섬유 웹의 자동 3차원 정량화 — 논문 코드와 검증용 합성 팬텀.

Code and synthetic phantoms for: M. Park, J. Eun, and I. Sul, "Automatic Three-dimensional Quantification of SEM Nanofiber Webs Using Orientation Lifting and Cubic Bézier Curves," *Composites Research*, Vol. 39, No. 6, 2026 (in press).

## 구성

| 경로 | 내용 |
|---|---|
| `cfmsMetaball/_8_bezier3d.py` | 제안 방법: (x, y, θ) 리프팅, 거리변환 게이트, 추적, Bézier 관 맞춤, 층 좌표 |
| `cfmsMetaball/_1_cvPrestep.py`, `_6_statistics.py` | 전처리와 통계 |
| `cfmsMetaball/phantom_fibers.py`, `make_phantoms.py` | 합성 팬텀 생성 |
| `cfms2010/` | 비교 기준인 2010년 메타볼 방법의 파이썬 재현 |
| `bezier_ground_truth.py`, `phantom_metrics.py` | 정답 대조와 평가 지표 |
| `run_phantom_benchmark.py` | 팬텀 120장에서 두 방법을 비교 (논문 Table 4~6) |
| `run_2026Bezier.py` | 영상 한 장을 처리하는 실행기 |
| `pics/phantoms/`, `pics/phantoms_rep/` | 팬텀 12종과 시작값을 바꾼 반복 108장, 섬유별 정답 CSV |
| `results/` | 논문에 쓴 팬텀 결과 (120장 × 2방법) |

## 실행

[uv](https://docs.astral.sh/uv/)가 필요하다. 패키지 버전은 `uv.lock`으로 고정했다.

```bash
uv sync
uv run python run_phantom_benchmark.py --workers 8   # outputs/ 에 저장
uv run python make_phantoms.py                       # 팬텀 다시 만들기
uv run python run_2026Bezier.py --batch <영상 경로>   # GUI 없이 한 장 처리
```

고정한 버전에서는 `outputs/phantom_benchmark_runs.csv`가 처리 시간(`time_s`)을 빼고 `results/`의 값과 같다.
OpenCV 버전이 다르면 추적 결과가 달라져 값이 바뀐다.

## 들어 있지 않은 것

논문에 쓴 SEM 영상과 그 영상에서 나온 결과 파일은 넣지 않았다. SEM 영상의 출처는 다음 논문이다.
I.H. Sul, Y.J. Cho, and C.K. Park, *Textile Research Journal*, Vol. 80, No. 11, 2010, pp. 995-1003, doi:10.1177/0040517509348333.

## 라이선스

MIT. `LICENSE` 참조.
