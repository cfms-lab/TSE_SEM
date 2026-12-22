"""합성 팬텀 120장에서 제안 방법(Bézier)과 기준 방법(2010 메타볼)을 같은 지표로 비교한다 (논문 Table 4~6).

입력: pics/phantoms/*.png (12종, 반복 0) + pics/phantoms_rep/<name>_s<1..9>.png (같은 조건, 시작값만 다름)
평가: bezier_ground_truth.evaluate_ground_truth 를 두 방법에 똑같이 적용
      (화면 안 표본만, 거리 max(3, 0.8r) px, 축각 20°, 다대일 대응).
추가 지표: 교차부/비교차부 반지름 MAE, 가려진 중심선 재현율, 정답 섬유당 조각 수, 오연결률,
      교차점 상하 판정 정확도, 고리에 놓인 제약의 비율, 조정 뒤 위반 비율, 최종 층 좌표와 정답 깊이의 Spearman ρ.
출력: outputs/phantom_benchmark_runs.csv, outputs/phantom_benchmark_summary.json

    uv run python run_phantom_benchmark.py [--workers N]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent

from cfmsMetaball._1_cvPrestep import _1_CVPre
from cfmsMetaball._8_bezier3d import _8_Bezier3D
from cfms2010 import Metaball2010
from bezier_ground_truth import load_phantom_ground_truth, evaluate_ground_truth, _visibility_label
from phantom_metrics import gt_tubes, gt_crossings, axial_diff, summarize

OUT = ROOT / "outputs"
BZ_SCALES = (1.2, 1.8, 2.6, 3.8, 5.5, 8.0, 11.5, 16.0)
NAMES = ["phA_count06", "phA_count12", "phA_count24", "phB_kappa00", "phB_kappa04", "phB_kappa16",
         "phC_layers1", "phC_layers3", "phC_layers5", "phD_radius03", "phD_radius06", "phD_radius10"]
N_REP = 10


# ------------------------------------------------------------------ 두 방법의 검출을 공통 형식으로
def bezier_run(gray):
    cvpre = _1_CVPre(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 75, 255)
    return _8_Bezier3D(cvpre, n_theta=18, scales=BZ_SCALES, elong=2.5, sensitivity=1.0,
                       gap_max=16.0, max_seg=4, min_len=14.0, crop_bottom=0)


def bezier_dets(bz):
    """검출 객체: 추적 중심선 P, 평균 반지름, 밝기; 표본 수준 반지름은 Bézier 위 1 px 간격 r(s)."""
    out = []
    for f in bz.fibers:
        xy, s, r = f.samples_on_bezier(1.0)
        out.append(dict(pts=np.asarray(f.P, float), r=0.5 * (f.r0 + f.r1), bright=float(f.bright),
                        sxy=xy, sr=r, z=float(f.z), fid=f.ID))
    return out


def _resample(pts, rr, ds):
    """ball 중심 폴리라인을 호길이 ds 간격으로 다시 표본화 (반지름은 선형 보간). Bézier 궤적(1.5 px 걸음)과 표본 밀도를 맞춘다."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    if cum[-1] <= ds:
        return pts, rr
    want = np.arange(0.0, cum[-1] + 1e-9, ds)
    return (np.stack([np.interp(want, cum, pts[:, 0]), np.interp(want, cum, pts[:, 1])], axis=1),
            np.interp(want, cum, rr))


def metaball_dets(mb):
    """2010 메타볼: 골격 호(line) 하나를 검출 객체로. 중심선 = ball 중심 폴리라인을 1.5 px 간격으로 재표본화(제안 방법의 걸음과 같게),
    표본 수준 반지름 = ball 의 내접원 반지름을 1 px 간격으로 보간."""
    lines = {}
    for b in mb.balls:
        lines.setdefault(b.line, []).append(b)
    out = []
    for lid, balls in lines.items():
        if len(balls) < 2:
            continue
        pts = np.array([[b.X, b.Y] for b in balls], float)
        rr = np.array([b.R for b in balls], float)
        p15, _ = _resample(pts, rr, 1.5)
        p1, r1 = _resample(pts, rr, 1.0)
        out.append(dict(pts=p15, r=float(np.median(rr)), bright=float(np.mean([b.Z for b in balls])),
                        sxy=p1, sr=r1, z=float(np.mean([b.Z for b in balls])), fid=lid))
    return out


def adapters(dets):
    return [SimpleNamespace(P=d["pts"], r0=float(d["r"]), r1=float(d["r"]), z=float(d["bright"])) for d in dets]


# ------------------------------------------------------------------ 추가 지표
def _tangent(P):
    t = np.gradient(np.asarray(P, float), axis=0)
    return np.degrees(np.arctan2(t[:, 1], t[:, 0])) % 180.0


def assign_samples(xy, ang, gtf, shape):
    """표본마다 커버리지 기준(거리 max(3,0.8r)·축각 20°)을 만족하는 가장 가까운 정답 섬유 id 와 정답 반지름."""
    H, W = shape
    best = np.full(len(xy), -1, np.int64); bestd = np.full(len(xy), np.inf); bestr = np.zeros(len(xy))
    for f in gtf:
        if f.visible_fraction < 0.2:
            continue
        G = f.points; GA = _tangent(G)
        inside = (G[:, 0] >= 0) & (G[:, 0] < W) & (G[:, 1] >= 0) & (G[:, 1] < H)
        if not inside.any():
            continue
        G, GA = G[inside], GA[inside]
        d = np.hypot(xy[:, 0:1] - G[None, :, 0], xy[:, 1:2] - G[None, :, 1])
        k = np.argmin(d, axis=1); dmin = d[np.arange(len(xy)), k]
        ok = (dmin <= max(3.0, 0.8 * f.radius)) & (axial_diff(ang, GA[k]) <= 20.0) & (dmin < bestd)
        best[ok] = f.fiber_id; bestd[ok] = dmin[ok]; bestr[ok] = f.radius
    return best, bestr


def extra_metrics(dets, gtf, shape, crossings):
    """교차부/비교차부 반지름 MAE, 정답 섬유당 조각 수, 오연결률, 검출→정답 다수 대응표."""
    by_id = {f.fiber_id: f for f in gtf}
    zone_err, out_err = [], []
    frag = {}                      # gt id -> 검출 수
    misconn = 0; n_assigned_det = 0
    majority = {}
    for d in dets:
        xy = np.asarray(d["sxy"], float); rr = np.asarray(d["sr"], float)
        if len(xy) < 2:
            continue
        ang = _tangent(xy)
        gid, rgt = assign_samples(xy, ang, gtf, shape)
        m = gid >= 0
        if m.sum() < 5:
            continue
        n_assigned_det += 1
        ids, counts = np.unique(gid[m], return_counts=True)
        maj = int(ids[np.argmax(counts)])
        majority[d["fid"]] = maj
        frag[maj] = frag.get(maj, 0) + 1
        if (counts >= 5).sum() >= 2:
            misconn += 1
        # 교차 영역 판정: 배정된 정답 섬유 i 의 교차 중심에서 (r_i + r_j + 2) 안
        err = np.abs(rr[m] - rgt[m])
        inz = np.zeros(m.sum(), bool)
        pts = xy[m]; gids = gid[m]
        for c in crossings:
            i, j = c["i"], c["j"]
            sel = (gids == i) | (gids == j)
            if not sel.any():
                continue
            tol = by_id[i].radius + by_id[j].radius + 2.0
            dd = np.hypot(pts[sel, 0] - c["x"], pts[sel, 1] - c["y"])
            idx = np.nonzero(sel)[0][dd <= tol]
            inz[idx] = True
        zone_err.extend(err[inz].tolist()); out_err.extend(err[~inz].tolist())
    n_gt_vis = sum(1 for f in gtf if f.visible_fraction >= 0.2)
    fr = list(frag.values())
    return dict(
        radius_mae_cross=float(np.mean(zone_err)) if zone_err else np.nan,
        radius_mae_noncross=float(np.mean(out_err)) if out_err else np.nan,
        n_samples_cross=len(zone_err), n_samples_noncross=len(out_err),
        fragments_per_gt=float(np.mean(fr)) if fr else np.nan,
        gt_fragmented=float(np.mean([v >= 2 for v in fr])) if fr else np.nan,
        gt_detected=len(fr), n_gt_vis=n_gt_vis,
        misconnection_rate=float(misconn / n_assigned_det) if n_assigned_det else np.nan,
        n_assigned_det=n_assigned_det, n_misconn=misconn,
    ), majority


def _scc_edges_in_cycles(edges, n):
    """Tarjan SCC — 크기 2 이상인 강연결성분 안의 간선 수."""
    adj = [[] for _ in range(n)]
    for o, u in edges:
        adj[o].append(u)
    index = {}; low = {}; stack = []; onst = set(); comp = {}; cnt = [0]; cid = [0]
    sys.setrecursionlimit(10000)

    def strong(v):
        index[v] = low[v] = cnt[0]; cnt[0] += 1; stack.append(v); onst.add(v)
        for w in adj[v]:
            if w not in index:
                strong(w); low[v] = min(low[v], low[w])
            elif w in onst:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            while True:
                w = stack.pop(); onst.discard(w); comp[w] = cid[0]
                if w == v:
                    break
            cid[0] += 1
    for v in range(n):
        if v not in index:
            strong(v)
    sizes = {}
    for v, c in comp.items():
        sizes[c] = sizes.get(c, 0) + 1
    in_cycle = sum(1 for o, u in edges if comp[o] == comp[u] and sizes[comp[o]] > 1)
    n_cyclic_comp = sum(1 for c, s in sizes.items() if s > 1)
    return in_cycle, n_cyclic_comp


def crossing_metrics(bz, majority, gtf, crossings):
    """Bézier 교차점의 상하 판정 정확도, 고리 비율, 완화 뒤 위반 비율, 최종 z 와 정답 깊이의 ρ."""
    by_id = {f.fiber_id: f for f in gtf}
    n = len(bz.crossings); valid = 0; correct = 0; geo_valid = 0
    for over, under, x, y in bz.crossings:
        gi, gj = majority.get(over), majority.get(under)
        if gi is None or gj is None or gi == gj:
            continue
        # 정답에서도 실제로 교차하는 두 섬유인가 (교차 중심 20 px 안)
        near = [c for c in crossings if {c["i"], c["j"]} == {gi, gj} and np.hypot(c["x"] - x, c["y"] - y) <= 20.0]
        if not near:
            continue
        geo_valid += 1
        zi, zj = by_id[gi].z, by_id[gj].z
        if zi == zj:
            continue
        valid += 1
        correct += int(zi > zj)
    edges = [(o, u) for o, u, _x, _y in bz.crossings]
    in_cycle, n_cyc = _scc_edges_in_cycles(edges, len(bz.fibers)) if edges else (0, 0)
    z = np.array([f.z for f in bz.fibers])
    viol_order = sum(1 for o, u in edges if z[o] <= z[u])
    viol_margin = sum(1 for o, u in edges if z[o] - z[u] < 1.0 - 1e-6)
    # 최종 z vs 정답 깊이 (정답 섬유마다 다수 대응 검출 중 첫 번째)
    per_gt = {}
    for fid, g in majority.items():
        per_gt.setdefault(g, fid)
    zt = [by_id[g].z for g in per_gt]; zp = [float(z[fid]) for fid in per_gt.values()]
    rho = np.nan
    if len(zt) >= 3 and np.std(zt) > 0 and np.std(zp) > 0:
        from scipy.stats import spearmanr
        rho = float(spearmanr(zp, zt).correlation)
    return dict(n_cross=n, n_cross_geo_valid=geo_valid, n_cross_decidable=valid, cross_correct=correct,
                cross_acc=float(correct / valid) if valid else np.nan,
                edges_in_cycle=in_cycle, cycle_frac=float(in_cycle / n) if n else np.nan, n_cyclic_components=n_cyc,
                viol_order=viol_order, viol_order_frac=float(viol_order / n) if n else np.nan,
                viol_margin=viol_margin, viol_margin_frac=float(viol_margin / n) if n else np.nan,
                rho_layer_z=rho, n_rho=len(zt))


# ------------------------------------------------------------------ 실행
def run_one(path: Path, name: str, rep: int):
    gray = cv2.imread(str(path), 0)
    gtf = load_phantom_ground_truth(path)
    masks, label = gt_tubes(gtf, gray.shape)
    crossings = gt_crossings(gtf, masks, gray.shape)
    rows = []
    t0 = time.time(); bz = bezier_run(gray); t_bz = time.time() - t0
    t0 = time.time(); mb = Metaball2010(gray, nm_per_px=None); t_mb = time.time() - t0
    for method, dets, tsec in (("bezier", bezier_dets(bz), t_bz), ("metaball", metaball_dets(mb), t_mb)):
        new = evaluate_ground_truth(adapters(dets), gtf, gray.shape, predicted_layers=1)
        ex, majority = extra_metrics(dets, gtf, gray.shape, crossings)
        row = dict(name=name, rep=rep, method=method, time_s=tsec, n_gt=new.n_gt, n_det=new.n_detected,
                   recall=new.centerline_recall, precision=new.centerline_precision, f1=new.centerline_f1,
                   visible_recall=new.visible_recall, occluded_recall=new.occluded_recall,
                   angle_mae=new.angle_mae_deg, radius_mae=new.radius_mae_px,
                   depth_rho=new.depth_spearman if new.depth_spearman is not None else np.nan,
                   n_gt_crossings=len(crossings))
        row.update(ex)
        if method == "bezier":
            row.update(crossing_metrics(bz, majority, gtf, crossings))
            row.update(seg_per_fiber=bz.seg_per_fiber, n_seeds=bz.n_seeds)
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4, help="병렬 프로세스 수")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    jobs = []
    for name in NAMES:
        for rep in range(N_REP):
            path = (ROOT / "pics" / "phantoms" / f"{name}.png" if rep == 0
                    else ROOT / "pics" / "phantoms_rep" / f"{name}_s{rep}.png")
            if not path.exists():
                raise SystemExit(f"missing {path}")
            jobs.append((path, name, rep))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for (_path, name, rep), rr in zip(jobs, pool.map(run_one, *zip(*jobs))):
            rows.extend(rr)
            b = rr[0]; m = rr[1]
            print(f"{name:13s} r{rep} BZ rec {b['recall']:.2f} prec {b['precision']:.2f} occ {b['occluded_recall']:.2f} "
                  f"radMAE {b['radius_mae']:.2f} (x {b['radius_mae_cross']:.2f}/{b['radius_mae_noncross']:.2f}) frag {b['fragments_per_gt']:.2f} "
                  f"mis {b['misconnection_rate']:.2f} | MB rec {m['recall']:.2f} prec {m['precision']:.2f} occ {m['occluded_recall']:.2f} "
                  f"radMAE {m['radius_mae']:.2f} (x {m['radius_mae_cross']:.2f}/{m['radius_mae_noncross']:.2f}) frag {m['fragments_per_gt']:.2f} mis {m['misconnection_rate']:.2f} "
                  f"| cross acc {b['cross_acc']:.2f} ({b['n_cross_decidable']}/{b['n_cross']}) cyc {b['cycle_frac']:.2f} viol {b['viol_order_frac']:.2f} rhoZ {b['rho_layer_z']:.2f}",
                  flush=True)
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with (OUT / "phantom_benchmark_runs.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    # 요약: 조건별 (rep0 단독 / 10장 평균±SD) × 방법
    metrics = ["n_gt", "n_det", "recall", "precision", "occluded_recall", "angle_mae", "radius_mae", "depth_rho",
               "radius_mae_cross", "radius_mae_noncross", "fragments_per_gt", "gt_fragmented", "misconnection_rate",
               "n_cross", "n_cross_geo_valid", "n_cross_decidable", "cross_acc", "cycle_frac", "n_cyclic_components",
               "viol_order_frac", "viol_margin_frac", "rho_layer_z", "time_s", "seg_per_fiber"]
    summary = {}
    for method in ("bezier", "metaball"):
        for name in NAMES:
            sub = [r for r in rows if r["method"] == method and r["name"] == name]
            r0 = [r for r in sub if r["rep"] == 0]
            summary[f"{method}/{name}"] = {
                "rep0": {k: (r0[0].get(k) if r0 else None) for k in metrics},
                "all": {k: summarize([r.get(k, np.nan) for r in sub]) for k in metrics},
            }
        allm = [r for r in rows if r["method"] == method]
        summary[f"{method}/ALL"] = {"all": {k: summarize([r.get(k, np.nan) for r in allm]) for k in metrics}}
    (OUT / "phantom_benchmark_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
