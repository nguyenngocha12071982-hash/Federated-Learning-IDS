"""
analyze_results.py  -  Tổng hợp kết quả cho mục 3.3 và 3.4 của báo cáo
Người thực hiện: Nguyễn Ngọc Hà

Đọc các file CSV kết quả thực nghiệm (do các thành viên chạy ở mục 3.2) và sinh ra:
  * Bảng 3.x tổng hợp chỉ số (CSV + Markdown)       -> dán vào mục 3.4.1
  * Bảng chỉ số hội tụ                              -> dán vào mục 3.4.2
  * Bảng so sánh IID / Non-IID                      -> dán vào mục 3.3
  * Hình đường hội tụ, cột IID vs Non-IID, độ nhạy mu (PNG, 200 dpi)

Cách dùng:
    python analyze_results.py --results results --out analysis_out \
           --clients-per-round 5 --param-bytes 73992

Quy ước tên file trong thư mục --results
  centralized.csv                 1 dòng : accuracy,precision,recall,f1
  local_only.csv                  mỗi client 1 dòng : client,accuracy,precision,recall,f1
  <algo>_<partition>.csv          mỗi vòng 1 dòng   : round,loss,accuracy,precision,recall,f1[,time_s]
        algo      : fedavg | fedprox_mu0.01 | fedprox_mu0.1 | fedprox_mu1.0 (hoặc mu khác)
        partition : iid | a0.5 | a0.1   (a = tham số alpha của phân phối Dirichlet)
  perclass_<algo>_<partition>.csv (tuỳ chọn) : class,precision,recall,f1,support
  partition_<partition>.csv       (tuỳ chọn) : client,class,count  (số mẫu mỗi lớp tại mỗi client)
                                   -> tính mức lệch Jensen–Shannon và vẽ heatmap phân bố nhãn (mục 3.3a)
Các chỉ số precision/recall/f1 là macro-average, đo trên tập kiểm thử chung sau mỗi vòng.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": ["Liberation Serif", "DejaVu Serif"], "font.size": 11,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100})

PART_ORDER = ["iid", "a0.5", "a0.1"]
PART_LABEL = {"iid": "IID", "a0.5": "Non-IID (α = 0.5)", "a0.1": "Non-IID (α = 0.1)"}
METRICS = ["accuracy", "precision", "recall", "f1"]
METRIC_LABEL = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score"}


# ----------------------------------------------------------------------------- đọc dữ liệu
def load_runs(results_dir: str) -> Dict[tuple, pd.DataFrame]:
    runs = {}
    for path in glob.glob(os.path.join(results_dir, "*.csv")):
        name = os.path.basename(path)[:-4]
        m = re.fullmatch(r"(fedavg|fedprox_mu[0-9.]+)_(iid|a[0-9.]+)", name)
        if m:
            runs[(m.group(1), m.group(2))] = pd.read_csv(path).sort_values("round")
    return runs


def algo_label(a: str) -> str:
    return "FedAvg" if a == "fedavg" else "FedProx (μ = %s)" % a.split("mu")[1]


def algo_sort_key(a: str):
    return (0, 0.0) if a == "fedavg" else (1, float(a.split("mu")[1]))


def best_prox(runs, part: str, k: int = 5) -> Optional[str]:
    """Chọn mu cho F1 cuối (trung bình k vòng cuối) cao nhất trong phân vùng `part`."""
    cand = {a: r["f1"].tail(k).mean() for (a, p), r in runs.items() if p == part and a != "fedavg"}
    return max(cand, key=cand.get) if cand else None


# ----------------------------------------------------------------------------- chỉ số hội tụ
def convergence_stats(df: pd.DataFrame, f1_ref: float, comm_per_round: float,
                      k_final: int = 5, k_std: int = 10) -> dict:
    f1 = df["f1"].to_numpy()
    out = {
        "final_f1": f1[-k_final:].mean(),
        "best_f1": f1.max(),
        "best_round": int(df["round"].iloc[f1.argmax()]),
        "std_last": f1[-k_std:].std(ddof=0),
        "oscillation": np.abs(np.diff(f1)).mean() if len(f1) > 1 else np.nan,
    }
    for tau in (0.90, 0.95):
        hit = np.where(f1 >= tau * f1_ref)[0]
        r = int(df["round"].iloc[hit[0]]) if len(hit) else None
        out[f"R_{int(tau * 100)}"] = r
        out[f"MB_{int(tau * 100)}"] = (r * comm_per_round / 1e6) if r is not None else None
    if "time_s" in df.columns:
        out["time_per_round_s"] = df["time_s"].mean()
    return out


# ----------------------------------------------------------------------------- hình vẽ
def fig_convergence(runs, part, f1_ref, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, met in zip(axes, ["accuracy", "f1"]):
        for a in sorted({a for (a, p) in runs if p == part}, key=algo_sort_key):
            d = runs[(a, part)]
            ax.plot(d["round"], d[met], label=algo_label(a), lw=1.8,
                    ls="-" if a == "fedavg" else "--")
        if f1_ref is not None and met == "f1":
            ax.axhline(f1_ref, color="gray", ls=":", label="Centralized")
        ax.set_xlabel("Vòng huấn luyện (round)")
        ax.set_ylabel(METRIC_LABEL[met])
        ax.set_title(f"{METRIC_LABEL[met]} – {PART_LABEL.get(part, part)}")
        ax.legend(fontsize=9)
    fig.tight_layout()
    p = os.path.join(outdir, f"fig_convergence_{part}.png")
    fig.savefig(p, dpi=200); plt.close(fig)
    return p


def fig_iid_vs_noniid(runs, parts, outdir, k=5):
    algos = ["fedavg"]
    for part in parts:
        b = best_prox(runs, part)
        if b and b not in algos:
            algos.append(b)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.8 / max(len(algos), 1)
    for i, a in enumerate(algos):
        vals = [runs[(a, p)]["f1"].tail(k).mean() if (a, p) in runs else np.nan for p in parts]
        ax.bar(np.arange(len(parts)) + i * w, vals, w, label=algo_label(a))
    ax.set_xticks(np.arange(len(parts)) + w * (len(algos) - 1) / 2)
    ax.set_xticklabels([PART_LABEL.get(p, p) for p in parts])
    ax.set_ylabel("F1-score (macro)"); ax.legend(fontsize=9)
    fig.tight_layout()
    p = os.path.join(outdir, "fig_iid_vs_noniid.png")
    fig.savefig(p, dpi=200); plt.close(fig)
    return p


def fig_mu_sensitivity(runs, parts, outdir, k=5):
    mus = sorted({float(a.split("mu")[1]) for (a, _) in runs if a != "fedavg"})
    if not mus:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for part in parts:
        ys = [runs[(f"fedprox_mu{m:g}", part)]["f1"].tail(k).mean()
              if (f"fedprox_mu{m:g}", part) in runs else np.nan for m in mus]
        ax.plot(mus, ys, marker="o", label=PART_LABEL.get(part, part))
        if ("fedavg", part) in runs:
            ax.axhline(runs[("fedavg", part)]["f1"].tail(k).mean(), ls=":", lw=1, color=ax.lines[-1].get_color())
    ax.set_xscale("log"); ax.set_xlabel("Hệ số proximal μ"); ax.set_ylabel("F1-score (macro)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    p = os.path.join(outdir, "fig_mu_sensitivity.png")
    fig.savefig(p, dpi=200); plt.close(fig)
    return p



# ----------------------------------------------------------------------------- thống kê phân vùng dữ liệu
def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen–Shannon divergence (log cơ số 2, giá trị trong [0, 1])."""
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def partition_stats(results_dir: str, outdir: str):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "partition_*.csv"))):
        part = os.path.basename(path)[10:-4]
        d = pd.read_csv(path)
        mat = d.pivot_table(index="client", columns="class", values="count", aggfunc="sum", fill_value=0)
        glob_p = mat.sum(axis=0).to_numpy(dtype=float)
        js = [js_divergence(mat.loc[k].to_numpy(dtype=float), glob_p) for k in mat.index if mat.loc[k].sum() > 0]
        rows.append({"Phân phối": PART_LABEL.get(part, part),
                     "Số lớp trung bình mỗi client": float((mat > 0).sum(axis=1).mean()),
                     "Số mẫu nhỏ nhất / lớn nhất mỗi client": f"{int(mat.sum(axis=1).min())} / {int(mat.sum(axis=1).max())}",
                     "JS trung bình": float(np.mean(js))})
        frac = mat.div(mat.sum(axis=1).replace(0, 1), axis=0)
        fig, ax = plt.subplots(figsize=(7.5, 4))
        im = ax.imshow(frac.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xlabel("Lớp nhãn"); ax.set_ylabel("Client")
        ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels(mat.columns, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(mat.shape[0])); ax.set_yticklabels(mat.index)
        ax.set_title(f"Tỉ lệ nhãn tại mỗi client – {PART_LABEL.get(part, part)}")
        ax.grid(False); fig.colorbar(im, ax=ax, label="Tỉ lệ mẫu của client")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, f"fig_partition_{part}.png"), dpi=200); plt.close(fig)
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(outdir, "table_partition_stats.csv"), index=False, encoding="utf-8-sig")
        print(pd.DataFrame(rows).round(4).to_string(index=False))

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis_out")
    ap.add_argument("--clients-per-round", type=int, default=5, help="K·C: số client mỗi vòng (10 × 50%% = 5)")
    ap.add_argument("--param-bytes", type=int, default=73992,
                    help="kích thước tham số mô hình (byte); d=78, C=2: 18 498 × 4 = 73 992")
    ap.add_argument("--k-final", type=int, default=5, help="số vòng cuối dùng để lấy trung bình")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    runs = load_runs(args.results)
    if not runs:
        raise SystemExit(f"Không tìm thấy file <algo>_<partition>.csv trong {args.results}")
    parts = [p for p in PART_ORDER if any(pp == p for (_, pp) in runs)] + \
            sorted({p for (_, p) in runs if p not in PART_ORDER})
    comm = 2 * args.clients_per_round * args.param_bytes   # tải xuống + tải lên mỗi vòng

    cen = pd.read_csv(os.path.join(args.results, "centralized.csv")) \
        if os.path.exists(os.path.join(args.results, "centralized.csv")) else None
    loc = pd.read_csv(os.path.join(args.results, "local_only.csv")) \
        if os.path.exists(os.path.join(args.results, "local_only.csv")) else None
    f1_ref = float(cen["f1"].iloc[0]) if cen is not None else max(r["f1"].max() for r in runs.values())

    # ---- Bảng 3.4.1: chỉ số cuối cùng của mọi phương pháp
    rows = []
    if cen is not None:
        rows.append({"Phương pháp": "Centralized", "Phân phối": "—",
                     **{METRIC_LABEL[m]: cen[m].iloc[0] for m in METRICS}})
    if loc is not None:
        rows.append({"Phương pháp": "Local-only (trung bình ± độ lệch chuẩn giữa các client)", "Phân phối": "—",
                     **{METRIC_LABEL[m]: f"{loc[m].mean():.4f} ± {loc[m].std(ddof=0):.4f}" for m in METRICS}})
    for part in parts:
        for a in sorted({a for (a, p) in runs if p == part}, key=algo_sort_key):
            d = runs[(a, part)]
            rows.append({"Phương pháp": algo_label(a), "Phân phối": PART_LABEL.get(part, part),
                         **{METRIC_LABEL[m]: d[m].tail(args.k_final).mean() for m in METRICS}})
    t341 = pd.DataFrame(rows)
    t341.to_csv(os.path.join(args.out, "table_3_4_1_metrics.csv"), index=False, encoding="utf-8-sig")

    # ---- Bảng 3.4.2: hội tụ
    rows = []
    for part in parts:
        for a in sorted({a for (a, p) in runs if p == part}, key=algo_sort_key):
            s = convergence_stats(runs[(a, part)], f1_ref, comm, args.k_final)
            rows.append({"Phân phối": PART_LABEL.get(part, part), "Thuật toán": algo_label(a), **s})
    t342 = pd.DataFrame(rows)
    t342.to_csv(os.path.join(args.out, "table_3_4_2_convergence.csv"), index=False, encoding="utf-8-sig")

    # ---- Bảng 3.3: IID vs Non-IID (mức suy giảm so với IID)
    rows = []
    algos = sorted({a for (a, _) in runs}, key=algo_sort_key)
    for a in algos:
        base = runs.get((a, "iid"))
        for part in parts:
            d = runs.get((a, part))
            if d is None:
                continue
            row = {"Thuật toán": algo_label(a), "Phân phối": PART_LABEL.get(part, part)}
            for m in METRICS:
                v = d[m].tail(args.k_final).mean()
                row[METRIC_LABEL[m]] = v
                if base is not None and part != "iid":
                    row[f"Δ{METRIC_LABEL[m]} so với IID"] = v - base[m].tail(args.k_final).mean()
            rows.append(row)
    t33 = pd.DataFrame(rows)
    t33.to_csv(os.path.join(args.out, "table_3_3_iid_vs_noniid.csv"), index=False, encoding="utf-8-sig")

    # ---- Chênh lệch FedProx (mu tốt nhất) so với FedAvg
    rows = []
    for part in parts:
        b = best_prox(runs, part)
        if b and ("fedavg", part) in runs:
            fa, fp = runs[("fedavg", part)], runs[(b, part)]
            rows.append({"Phân phối": PART_LABEL.get(part, part), "μ tốt nhất": b.split("mu")[1],
                         **{f"Δ{METRIC_LABEL[m]} (FedProx − FedAvg)":
                            fp[m].tail(args.k_final).mean() - fa[m].tail(args.k_final).mean() for m in METRICS},
                         "Δ độ lệch chuẩn F1 (10 vòng cuối)":
                         fp["f1"].tail(10).std(ddof=0) - fa["f1"].tail(10).std(ddof=0)})
    t_gain = pd.DataFrame(rows)
    t_gain.to_csv(os.path.join(args.out, "table_fedprox_vs_fedavg.csv"), index=False, encoding="utf-8-sig")

    # ---- Recall theo lớp (nếu có)
    pc = {}
    for path in glob.glob(os.path.join(args.results, "perclass_*.csv")):
        pc[os.path.basename(path)[9:-4]] = pd.read_csv(path)
    if pc:
        merged = None
        for key, d in sorted(pc.items()):
            d = d[["class", "recall"]].rename(columns={"recall": key})
            merged = d if merged is None else merged.merge(d, on="class", how="outer")
        merged.to_csv(os.path.join(args.out, "table_perclass_recall.csv"), index=False, encoding="utf-8-sig")

    # ---- Xuất Markdown tổng hợp
    with open(os.path.join(args.out, "tables.md"), "w", encoding="utf-8") as f:
        for title, t in [("Bảng 3.4.1 - Chỉ số đánh giá", t341), ("Bảng 3.4.2 - Hội tụ", t342),
                         ("Bảng 3.3 - IID vs Non-IID", t33), ("FedProx so với FedAvg", t_gain)]:
            f.write(f"\n### {title}\n\n")
            f.write(t.to_markdown(index=False, floatfmt=".4f") if hasattr(t, "to_markdown") else t.to_string(index=False))
            f.write("\n")

    # ---- Hình
    figs = [fig_convergence(runs, p, f1_ref if cen is not None else None, args.out) for p in parts]
    figs.append(fig_iid_vs_noniid(runs, parts, args.out, args.k_final))
    figs.append(fig_mu_sensitivity(runs, parts, args.out, args.k_final))
    partition_stats(args.results, args.out)
    print("Đã ghi vào", args.out)
    for p in [x for x in figs if x]:
        print("  ", os.path.basename(p))
    print(t341.round(4).to_string(index=False))
    print(t342.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
