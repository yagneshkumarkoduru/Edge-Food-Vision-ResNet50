"""
Tables and figures of the preprint (paper/) from committed result files only.

Inputs (results/food101c/v2_rescore/):
  bench_test_<ckpt>_seed<s>_testpool.json   own operating points of every method (CPU re-score)
  meta_margin_<ckpt>_seed<s>_testpool.json  RTC-FC (family-conformal margin) and its ablations
  curves_<ckpt>_seed<s>_testpool.json/.npz  per-condition operating curves, matched comparisons
Outputs:
  paper/tables/*.tex   LaTeX table bodies (\\input by paper/main.tex)
  paper/tables/*.md    the same tables in markdown (used in paper/PAPER.md)
  paper/figures/frontier_<arch>.pdf/.png
  paper/tables/numbers.json  every number quoted in the text

Usage: python -m src.food101c.paper_tables   (needs numpy; matplotlib for the figure)
"""

import glob
import json
import os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(REPO, "results", "food101c", "v2_rescore")
TAB = os.path.join(REPO, "paper", "tables")
FIG = os.path.join(REPO, "paper", "figures")
SEEDS = (0, 1, 2)

ETA_ROWS = [("eta_splitcp", "ETA + split CP", "--"), ("eacp2", "EACP ($k=2$)", "\\citep{kasa2025adapting}"),
            ("ecp_tuned_eta", "EACP, $k$ tuned", "\\citep{kasa2025adapting}"),
            ("qtc_eta", "QTC", "\\citep{yilmaz2022testtime}"), ("chr-_eta", "CHR$^-$", "\\citep{yilmaz2022testtime}"),
            ("dcr_eta", "DCR", "\\citep{yilmaz2022testtime}"), ("sac_cp_eta", "SAC-CP", "\\citep{salvador2021frustratingly}"),
            ("rtc_mse_eta", "Regressor, no margin", "ablation"), ("rtc_eta", "Pinball regressor (RTC)", "ablation"),
            ("RTCFC_eta", "\\textbf{RTC-FC (ours)}", "this work"), ("oracle_eta", "Oracle (test labels)", "reference")]
SRC_ROWS = [("splitcp", "Split CP", "--"), ("ecp2", "ECP ($k=2$)", "\\citep{kasa2025adapting}"),
            ("ecp_tuned", "ECP, $k$ tuned", "\\citep{kasa2025adapting}"),
            ("wcp", "Weighted CP", "\\citep{tibshirani2019conformal}"), ("qtc", "QTC", "\\citep{yilmaz2022testtime}"),
            ("chr-", "CHR$^-$", "\\citep{yilmaz2022testtime}"), ("dcr", "DCR", "\\citep{yilmaz2022testtime}"),
            ("sac_cp", "SAC-CP", "\\citep{salvador2021frustratingly}"), ("rtc_mse", "Regressor, no margin", "ablation"),
            ("rtc", "Pinball regressor (RTC)", "ablation"), ("RTCFC_src", "\\textbf{RTC-FC (ours)}", "this work"),
            ("aci", "ACI (test labels online)", "\\citep{gibbs2021adaptive}"),
            ("dtaci", "DtACI (test labels online)", "\\citep{gibbs2024conformal}"),
            ("oracle", "Oracle (test labels)", "reference")]
SHAPE_OF = {"RTCFC_eta": "rtc_mse_eta", "RTCFC_src": "rtc_mse"}   # RTC-FC = regressor shape + margin


def load(ckpt):
    B, M, C = {}, {}, {}
    for s in SEEDS:
        B[s] = json.load(open(os.path.join(RES, f"bench_test_{ckpt}_seed{s}_seed{s}_testpool.json")))
        M[s] = json.load(open(os.path.join(RES, f"meta_margin_{ckpt}_seed{s}_seed{s}_testpool.json")))
        C[s] = json.load(open(os.path.join(RES, f"curves_{ckpt}_seed{s}_seed{s}_testpool.json")))
    return B, M, C


def own_point(B, M, s, m):
    """(mean cov, mean size, min cov, frac conditions >= 0.90) at the method's own thresholds."""
    if m.startswith("RTCFC_"):
        kind = m.split("_")[1]
        d = M[s]["kinds"][kind]["summary"]["rtc_fc"]
        return d["mean_coverage"], d["mean_set_size"], d["min_coverage"], d["frac_cov_ge_0.90"]
    pc = B[s]["per_condition"]
    keys = [k for k in pc if not k.startswith("clean/") and m in pc[k]]
    cov = np.array([pc[k][m]["coverage"] for k in keys])
    size = np.array([pc[k][m]["set_size"] for k in keys])
    return cov.mean(), size.mean(), cov.min(), (cov >= 0.90).mean()


def matched(C, s, m, key):
    m = SHAPE_OF.get(m, m)
    row = C[s]["table"].get(m)
    if row is None:
        return None
    return row[key] if key == "mean_cov_0.90" else row[key]["mean_set_size"]


def fmt(v, nd=3, pct=False):
    v = [x for x in v if x is not None]
    if not v:
        return "n/r", "n/r"
    a = np.array(v, dtype=float) * (100 if pct else 1)
    m, sd = a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)
    f = f"{{:.{nd}f}}"
    tex = f"{f.format(m)} $\\pm$ {f.format(sd)}"
    md = f"{f.format(m)} +/- {f.format(sd)}"
    if len(v) < len(SEEDS):
        tex += f" ({len(v)}/3)"
        md += f" ({len(v)}/3)"
    return tex, md


def main_table(ckpt, rows, name, caption_md):
    B, M, C = load(ckpt)
    tex, md, nums = [], [], {}
    md.append("| Method | Source | Mean cov. | Mean set size | Worst-condition cov. | Conditions >= 0.90 (%) | Size at matched worst-condition cov. |")
    md.append("|---|---|---|---|---|---|---|")
    for m, label, src in rows:
        pts = [own_point(B, M, s, m) for s in SEEDS]
        mt = [matched(C, s, m, "frac1.0") for s in SEEDS]
        cells = [fmt([p[0] for p in pts]), fmt([p[1] for p in pts], 2), fmt([p[2] for p in pts]),
                 fmt([p[3] for p in pts], 0, pct=True), fmt(mt, 2)]
        if m in ("oracle", "oracle_eta", "aci"):   # held at 0.900 by construction: the >= 0.90 count is uninformative
            cells[3] = ("--", "--")
        nums[m] = {"mean_coverage": [p[0] for p in pts], "mean_set_size": [p[1] for p in pts],
                   "min_coverage": [p[2] for p in pts], "frac_ge_0.90": [p[3] for p in pts], "matched_worst_size": mt,
                   "matched_q10_size": [matched(C, s, m, "frac0.9") for s in SEEDS],
                   "matched_meancov_size": [matched(C, s, m, "mean_cov_0.90") for s in SEEDS]}
        srctex = src if src.startswith("\\") or src in ("--", "ablation", "reference", "this work") else src
        if m in ("aci", "oracle_eta") or (m == "oracle" and "aci" not in [r[0] for r in rows]):
            tex.append("\\midrule")
        tex.append(f"{label} & {srctex} & " + " & ".join(c[0] for c in cells) + " \\\\")
        mdlabel = label.replace("\\textbf{", "**").replace("}", "**").replace("$^-$", "-").replace("$k=2$", "k=2").replace("$k$", "k")
        mdsrc = src.replace("\\citep{", "[").replace("}", "]")
        md.append(f"| {mdlabel} | {mdsrc} | " + " | ".join(c[1] for c in cells) + " |")
    open(os.path.join(TAB, name + ".tex"), "w").write("\n".join(tex) + "\n")
    open(os.path.join(TAB, name + ".md"), "w").write(caption_md + "\n\n" + "\n".join(md) + "\n")
    return nums, B, M, C


def ablation_table(ckpt, name):
    _, M, C = load(ckpt)
    out, md, nums = [], ["| Variant | Margin (logit) | Mean cov. | Mean set size | Worst-condition cov. | Test families with every severity >= 0.90 (%) |",
                         "|---|---|---|---|---|---|"], {}
    for kind, kl in (("eta", "ETA logits"), ("src", "source model")):
        for var, label in (("rtc_mse_nomargin", "no margin"), ("rtc_fc_delta0.3", "$\\delta=0.3$ ($k=10$)"),
                           ("rtc_fc_delta0.2", "$\\delta=0.2$ ($k=11$)"), ("rtc_fc", "$\\delta=0.1$ ($k=12$, default)")):
            S = [M[s]["kinds"][kind]["summary"][var] for s in SEEDS]
            mar = [0.0 if var == "rtc_mse_nomargin" else (M[s]["kinds"][kind]["margin"] if var == "rtc_fc"
                   else M[s]["kinds"][kind]["ablation_margins"][var]) for s in SEEDS]
            cells = [fmt(mar, 2), fmt([x["mean_coverage"] for x in S]), fmt([x["mean_set_size"] for x in S], 2),
                     fmt([x["min_coverage"] for x in S]), fmt([x["frac_test_families_all_sev_ge_0.90"] for x in S], 0, pct=True)]
            nums[f"{kind}/{var}"] = {"margin": mar, **{k: [x[k] for x in S] for k in
                                     ("mean_coverage", "mean_set_size", "min_coverage", "frac_test_families_all_sev_ge_0.90")}}
            out.append(f"{kl}, {label} & " + " & ".join(c[0] for c in cells) + " \\\\")
            md.append(f"| {kl}, {label.replace('$', '').replace(chr(92), '')} | " + " | ".join(c[1] for c in cells) + " |")
    open(os.path.join(TAB, name + ".tex"), "w").write("\n".join(out) + "\n")
    open(os.path.join(TAB, name + ".md"), "w").write("\n".join(md) + "\n")
    return nums


def matching_table(ckpt, name):
    _, _, C = load(ckpt)
    rows = [("eta_splitcp", "ETA + split CP (constant)"), ("eacp2", "EACP ($k=2$)"), ("dcr_eta", "DCR"),
            ("rtc_mse_eta", "Regressor shape (RTC-FC)"), ("rtc_eta", "Pinball regressor (RTC)"), ("oracle_eta", "Oracle")]
    out, md = [], ["| Threshold shape (ETA logits) | Matched mean cov. 0.90 | Matched 90% of conditions >= 0.90 | Matched every condition >= 0.90 |",
                   "|---|---|---|---|"]
    for m, label in rows:
        cells = [fmt([matched(C, s, m, k) for s in SEEDS], 2) for k in ("mean_cov_0.90", "frac0.9", "frac1.0")]
        out.append(f"{label} & " + " & ".join(c[0] for c in cells) + " \\\\")
        md.append(f"| {label.replace('$', '')} | " + " | ".join(c[1] for c in cells) + " |")
    open(os.path.join(TAB, name + ".tex"), "w").write("\n".join(out) + "\n")
    open(os.path.join(TAB, name + ".md"), "w").write("\n".join(md) + "\n")


def family_rows(tag, ckpt):
    """Worst-severity coverage per test family (seed mean) for RTC-FC and EACP (k=2), ETA logits."""
    B, M, _ = load(ckpt)
    fams = sorted(M[0]["kinds"]["eta"]["summary"]["rtc_fc"]["family_min_coverage"])
    out = {}
    for f in fams:
        fc = [M[s]["kinds"]["eta"]["summary"]["rtc_fc"]["family_min_coverage"][f] for s in SEEDS]
        ea = [min(B[s]["per_condition"][f"{f}/s{v}"]["eacp2"]["coverage"] for v in range(1, 6)) for s in SEEDS]
        dc = [min(B[s]["per_condition"][f"{f}/s{v}"]["dcr_eta"]["coverage"] for v in range(1, 6)) for s in SEEDS]
        out[f] = (np.mean(fc), np.min(fc), np.mean(ea), np.mean(dc))
    return fams, out


def family_table(have):
    rows_r, rows_v = family_rows("r50", "ft"), (family_rows("vit", "ftvit") if "vit" in have else None)
    fams = rows_r[0]
    tex = ["\\begin{table}[h]", "\\centering", "\\small",
           "\\caption{Worst-severity coverage per test corruption family on ETA logits (mean over 3 seeds; "
           "for RTC-FC also the minimum over seeds). Target 0.90.}", "\\label{tab:family}",
           "\\begin{tabular}{l" + "cccc" * (2 if rows_v else 1) + "}", "\\toprule",
           "& \\multicolumn{4}{c}{ResNet-50}" + (" & \\multicolumn{4}{c}{ViT-B/16}" if rows_v else "") + " \\\\",
           "Family & RTC-FC & min & EACP & DCR" + (" & RTC-FC & min & EACP & DCR" if rows_v else "") + " \\\\", "\\midrule"]
    md = ["| Family | R50 RTC-FC | R50 RTC-FC min | R50 EACP | R50 DCR" + (" | ViT RTC-FC | ViT RTC-FC min | ViT EACP | ViT DCR" if rows_v else "") + " |",
          "|---" * (5 + (4 if rows_v else 0)) + "|"]
    for f in fams:
        a = rows_r[1][f]
        cells = [f"{x:.3f}" for x in a] + ([f"{x:.3f}" for x in rows_v[1][f]] if rows_v else [])
        name = f.replace("_", " ")
        tex.append(f"{name} & " + " & ".join(cells) + " \\\\")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(TAB, "family.tex"), "w").write("\n".join(tex) + "\n")
    open(os.path.join(TAB, "family.md"), "w").write("\n".join(md) + "\n")


def frontier_figure(ckpt, tag, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [("eacp2", "EACP (k=2)", "#1f77b4"), ("dcr_eta", "DCR", "#ff7f0e"), ("sac_cp_eta", "SAC-CP", "#8c564b"),
            ("qtc_eta", "QTC", "#9467bd"), ("rtc_eta", "Pinball regressor (RTC)", "#7f7f7f"),
            ("rtc_mse_eta", "Regressor shape of RTC-FC", "#2ca02c"), ("oracle_eta", "Oracle (test labels)", "#000000")]
    B, M, _ = load(ckpt)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for m, label, col in show:
        fr, sz = [], []
        for s in SEEDS:
            z = np.load(os.path.join(RES, f"curves_{ckpt}_seed{s}_seed{s}_testpool.npz"))
            mi = list(z["methods"]).index(m)
            cov, size = z["curves"][mi, :, :, 0], z["curves"][mi, :, :, 1]
            fr.append((cov >= 0.90).mean(0))
            sz.append(size.mean(0))
        fr, sz = np.mean(fr, 0), np.mean(sz, 0)
        o = np.argsort(sz)
        ax.plot(sz[o], 100 * fr[o], color=col, lw=1.6, ls="--" if m == "oracle_eta" else "-", label=label)
    for m, mk, label in (("eacp2", "o", "EACP, k=2 (own point)"), ("ecp_tuned_eta", "s", "EACP, k tuned (own point)"),
                         ("RTCFC_eta", "*", "RTC-FC (own point)")):
        p = np.array([own_point(B, M, s, m) for s in SEEDS])
        ax.scatter(p[:, 1].mean(), 100 * p[:, 3].mean(), marker=mk, s=90 if mk == "*" else 40, zorder=5,
                   color="#d62728" if mk == "*" else "#1f77b4", label=label)
    ax.set_xscale("log")
    ax.set_xlabel("mean prediction-set size (75 conditions, log scale)")
    ax.set_ylabel("conditions with coverage >= 0.90 (%)")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(-2, 102)
    ax.set_xlim(3, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"frontier_{tag}.{ext}"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    nums = {}
    for ckpt, tag in (("ft", "r50"), ("ftvit", "vit")):
        if len(glob.glob(os.path.join(RES, f"curves_{ckpt}_seed*_seed*_testpool.json"))) < 3:
            continue
        if not glob.glob(os.path.join(RES, f"meta_margin_{ckpt}_seed*_testpool.json")):
            continue
        n_eta, B, M, C = main_table(ckpt, ETA_ROWS, f"main_eta_{tag}", f"{tag}, ETA-adapted logits, protocol B, mean +/- sd over 3 seeds")
        n_src, *_ = main_table(ckpt, SRC_ROWS, f"main_src_{tag}", f"{tag}, source model, protocol B, mean +/- sd over 3 seeds")
        nums[tag] = {"eta": n_eta, "src": n_src, "ablation": ablation_table(ckpt, f"ablation_{tag}"),
                     "margins": {k: [M[s]["kinds"][k]["margin"] for s in SEEDS] for k in ("eta", "src")},
                     "train_family_scores": {k: [M[s]["kinds"][k]["train_family_scores"] for s in SEEDS] for k in ("eta", "src")},
                     "family_min_coverage_rtcfc": {k: [M[s]["kinds"][k]["summary"]["rtc_fc"]["family_min_coverage"] for s in SEEDS]
                                                   for k in ("eta", "src")},
                     "tau_D": [B[s]["tau_D"] for s in SEEDS]}
        matching_table(ckpt, f"matching_{tag}")
        try:
            frontier_figure(ckpt, tag, {"r50": "ResNet-50 + ETA, Food-101-C, protocol B",
                                        "vit": "ViT-B/16 + ETA, Food-101-C, protocol B"}[tag])
        except ImportError:
            print("matplotlib not available: figure skipped")
    family_table(nums)
    json.dump(nums, open(os.path.join(TAB, "numbers.json"), "w"), indent=1)
    print("wrote", TAB, FIG)


if __name__ == "__main__":
    main()
