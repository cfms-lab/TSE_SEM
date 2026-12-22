"""논문의 합성 팬텀 120장을 다시 만든다 (12종 × 시작값 10개).

반복 0 은 phantom_fibers.make_series 의 12종, 반복 1~9 는 시작값에 1000 × 반복 번호를 더한 것이다.

    uv run python make_phantoms.py [출력 폴더]      # 기본값 outputs/phantoms_regenerated
"""
import sys
from pathlib import Path

from cfmsMetaball.phantom_fibers import make_mat, make_series, save_phantom

CONDITIONS = (
    [(f"phA_count{n:02d}", dict(n_fibers=n, kappa=0, n_layers=3), 100 + n) for n in (6, 12, 24)]
    + [(f"phB_kappa{k:02d}", dict(n_fibers=16, kappa=k, mean_angle_deg=45.0, n_layers=3), 200 + k) for k in (0, 4, 16)]
    + [(f"phC_layers{n}", dict(n_fibers=15, kappa=0, n_layers=n), 300 + n) for n in (1, 3, 5)]
    + [(f"phD_radius{r:02d}", dict(n_fibers=10, kappa=0, r_range=(r, r), n_layers=3), 400 + r) for r in (3, 6, 10)]
)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/phantoms_regenerated")
    make_series(str(out / "phantoms"))
    rep_dir = out / "phantoms_rep"
    rep_dir.mkdir(parents=True, exist_ok=True)
    for name, kw, base in CONDITIONS:
        for rep in range(1, 10):
            img, gt = make_mat(256, seed=base + 1000 * rep, **kw)
            save_phantom(str(rep_dir / f"{name}_s{rep}.png"), img, gt)
    print("saved", out)


if __name__ == "__main__":
    main()
