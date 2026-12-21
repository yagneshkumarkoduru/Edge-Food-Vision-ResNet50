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
    if not np.all(np.isfinite(np.array(v, dtype=float))):
        return "$\\infty$", "inf"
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


def ablation_table(ckpt, name, kinds=("eta", "src")):
    _, M, C = load(ckpt)
    out, md, nums = [], ["| Variant | Margin (logit) | Mean cov. | Mean set size | Worst-condition cov. | Test families with every severity >= 0.90 (%) |",
                         "|---|---|---|---|---|---|"], {}
    for kind, kl in [x for x in (("eta", "ETA logits"), ("src", "source model")) if x[0] in kinds]:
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


PAIRS = [("Split CP", "eta_splitcp", "splitcp"), ("ECP / EACP, $k=2$", "eacp2", "ecp2"),
         ("ECP / EACP, $k$ tuned", "ecp_tuned_eta", "ecp_tuned"), ("Weighted CP", None, "wcp"),
         ("QTC", "qtc_eta", "qtc"), ("CHR$^-$", "chr-_eta", "chr-"), ("DCR", "dcr_eta", "dcr"),
         ("SAC-CP", "sac_cp_eta", "sac_cp"), ("Regressor, no margin", "rtc_mse_eta", "rtc_mse"),
         ("Pinball regressor (RTC)", "rtc_eta", "rtc"), ("\\textbf{RTC-FC (ours)}", "RTCFC_eta", "RTCFC_src")]
SETTINGS = [("r50", "eta", "Food ResNet-50 + ETA"), ("r50", "src", "Food ResNet-50"),
            ("vit", "eta", "Food ViT-B/16 + ETA"), ("vit", "src", "Food ViT-B/16"),
            ("c100", "eta", "CIFAR ResNet-18 + ETA"), ("c100", "src", "CIFAR ResNet-18"),
            ("c100q", "src", "CIFAR ResNet-18 INT8")]


def reliability_table(nums):
    """Per method: runs (setting x seed) in which every condition reaches 0.90, and mean set size
    relative to the per-condition oracle of the same setting and seed."""
    have = [st for st in SETTINGS if st[0] in nums and st[1] in nums[st[0]]]
    tex, md, out = [], ["| Method | Runs: every condition >= 0.90 | Runs: vacuous (all classes) | Runs: some condition < 0.90 | " +
                        " | ".join(h[2] for h in have) + " | Mean set size / oracle (non-vacuous runs) |", "|---" * (5 + len(have)) + "|"], {}
    for label, ke, ks in PAIRS:
        cells, ok_all, ratios, tot, vac_all = [], 0, [], 0, 0
        for tag, kind, _ in have:
            key = ke if kind == "eta" else ks
            d = nums[tag][kind].get(key) if key else None
            orc = nums[tag][kind].get("oracle_eta" if kind == "eta" else "oracle")
            if d is None:
                cells.append("--")
                continue
            Kc = 100 if tag.startswith("c100") else 101
            vac = [sz >= 0.95 * Kc for sz in d["mean_set_size"]]           # sets of (nearly) all classes
            ok = sum(1 for f, v in zip(d["frac_ge_0.90"], vac) if f >= 1.0 and not v)
            nv = int(sum(vac))
            ok_all += ok
            vac_all += nv
            tot += len(d["frac_ge_0.90"])
            ratios += [a / b for a, b, v in zip(d["mean_set_size"], orc["mean_set_size"], vac) if not v]
            cells.append(f"{ok}/{len(d['frac_ge_0.90'])}" + (f" ({nv} vac.)" if nv else ""))
        out[ke or ks] = {"runs_all_covered_nonvacuous": ok_all, "runs_vacuous": vac_all, "runs": tot,
                         "size_over_oracle_nonvacuous": float(np.mean(ratios))}
        miss = tot - ok_all - vac_all
        out[ke or ks]["runs_under_covered"] = miss
        tex.append(f"{label} & {ok_all} & {vac_all} & {miss} & " + " & ".join(cells) + f" & {np.mean(ratios):.2f} \\\\")
        md.append(f"| {label.replace('\\textbf{', '**').replace('}', '**').replace('$^-$', '-').replace('$k=2$', 'k=2').replace('$k$', 'k')} | "
                  f"{ok_all} | {vac_all} | {miss} | " + " | ".join(cells) + f" | {np.mean(ratios):.2f} |")
    open(os.path.join(TAB, "reliability.tex"), "w").write("\n".join(tex) + "\n")
    open(os.path.join(TAB, "reliability.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(TAB, "reliability_cols.tex"), "w").write(" & ".join(h[2].replace("Food ", "").replace("CIFAR ", "C100 ") for h in have) + "\n")
    return out


def reliability_figure(rel, nums):
    """Price (mean set size / oracle, non-vacuous runs) against reliability: share of the 21 runs in
    which every condition is covered (left) and share with a silent miss (right)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
    have = [st for st in SETTINGS if st[0] in nums and st[1] in nums[st[0]]]
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.7))
    offs = {"ECP / EACP, k tuned": (-95, 4), "QTC": (4, -9), "Pinball regressor (RTC)": (-40, 6), "DCR": (-22, -9),
            "SAC-CP": (4, 4), "CHR-": (4, -8), "Regressor, no margin": (-30, 7), "ECP / EACP, k=2": (-55, -10)}
    for label, ke, ks in PAIRS:
        r = rel[ke or ks]
        lab = label.replace("\\textbf{", "").replace("}", "").replace("$^-$", "-").replace("$k=2$", "k=2").replace("$k$", "k")
        ours = "RTC-FC" in label
        x = r["size_over_oracle_nonvacuous"]
        for i, (ax, y) in enumerate(((axs[0], 100 * r["runs_all_covered_nonvacuous"] / r["runs"]),
                                     (axs[1], 100 * r["runs_under_covered"] / r["runs"]))):
            ax.scatter(x, y, s=90 if ours else 30, marker="*" if ours else "o", color="#d62728" if ours else "#1f77b4", zorder=5)
            if (i == 0 and y == 0 and 0.9 < x < 1.6) or (i == 1 and y >= 90 and 0.9 < x < 1.8):
                continue
            if i == 1 and lab == "ECP / EACP, k tuned":
                off = (4, -10)
                ax.annotate(lab, (x, y), fontsize=6.5, xytext=off, textcoords="offset points")
                continue
            off = (-62, 4) if ours else offs.get(lab, (4, 3))
            ax.annotate(lab, (x, y), fontsize=6.5, xytext=off, textcoords="offset points")
    axs[0].annotate("EACP k=2, CHR-, DCR, SAC-CP, regressor without margin", (0.75, 0), fontsize=6.5, xytext=(-40, -11),
                    textcoords="offset points")
    axs[1].annotate("EACP k=2, CHR-, DCR, SAC-CP,\nregressor without margin, pinball RTC", (0.95, 100), fontsize=6.5,
                    xytext=(-120, -24), textcoords="offset points")
    axs[0].set_ylabel("runs: every condition >= 0.90 (%)")
    axs[1].set_ylabel("runs: some condition < 0.90 (%)")
    for ax in axs:
        ax.set_xlabel("mean set size / per-condition oracle")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 3]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.grid(alpha=0.3)
        ax.set_ylim(-14, 105)
    fig.suptitle(f"Label-free rules over {len(have)} settings x 3 seeds (no rule uses test labels)", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"reliability.{ext}"), dpi=200)
    plt.close(fig)


def cost_tables():
    """Threshold-rule cost (rule_cost.json), forward vs ETA cost and INT8 deployment numbers."""
    rc = json.load(open(os.path.join(REPO, "results", "food101c", "rule_cost.json")))
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(REPO, "results", "cifar100c", "run_c100_seed*.json")))]
    agg = json.load(open(os.path.join(REPO, "results", "food101c", "v2", "aggregate_v2.json")))["int8_v2"]["resnet50"]
    tex, md = [], ["| Rule | Threshold cost (us per image) | State kept between batches |", "|---|---|---|"]
    for name, d in rc["rules"].items():
        nm = name.replace("RTC-FC", "\\textbf{RTC-FC}") if "RTC-FC" in name else name
        tex.append(f"{nm} & {d['threshold_us_per_image']:.1f} & {d['state_bytes'] / 1024:.1f} KiB \\\\")
        md.append(f"| {name} | {d['threshold_us_per_image']:.1f} | {d['state_bytes'] / 1024:.1f} KiB ({d['state']}) |")
    open(os.path.join(TAB, "rule_cost.tex"), "w").write("\n".join(tex) + "\n")
    open(os.path.join(TAB, "rule_cost.md"), "w").write("\n".join(md) + "\n")
    nums = {"rule_cost": rc}
    if runs:
        def mm(get):
            v = [get(r) for r in runs]
            return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
        g18 = [r["cost_gpu"]["resnet18_cifar_b64"] for r in runs if "error" not in r["cost_gpu"]["resnet18_cifar_b64"]]
        g50 = [r["cost_gpu"]["resnet50_224_b64"] for r in runs if "error" not in r["cost_gpu"]["resnet50_224_b64"]]
        c18 = [r["cost_cpu"]["resnet18_cifar_b64"] for r in runs if "error" not in r["cost_cpu"]["resnet18_cifar_b64"]]
        rows = [("ResNet-18, $32\\times32$, T4 GPU, batch 64", g18, True), ("ResNet-50, $224\\times224$, T4 GPU, batch 64", g50, True),
                ("ResNet-18, $32\\times32$, host CPU, batch 64", c18, False)]
        t2, m2 = [], ["| Model and device | Forward (ms per batch) | ETA step (ms per batch) | Time ratio | Peak memory forward / ETA (MB) | Memory ratio |", "|---|---|---|---|---|---|"]
        nums["eta_cost"] = {}
        for lab, L, gpu in rows:
            if not L:
                continue
            f = np.mean([x["forward_ms"] for x in L]); e = np.mean([x["eta_step_ms"] for x in L])
            mem = (f"{np.mean([x['forward_peak_MB'] for x in L]):.0f} / {np.mean([x['eta_peak_MB'] for x in L]):.0f}" if gpu else "n/m")
            mr = (f"{np.mean([x['eta_over_forward_memory'] for x in L]):.1f}" if gpu else "n/m")
            t2.append(f"{lab} & {f:.1f} & {e:.1f} & {e / f:.1f} & {mem} & {mr} \\\\")
            m2.append(f"| {lab.replace('$', '').replace(chr(92) + 'times', 'x')} | {f:.1f} | {e:.1f} | {e / f:.1f} | {mem} | {mr} |")
            nums["eta_cost"][lab] = {"forward_ms": f, "eta_step_ms": e}
        open(os.path.join(TAB, "eta_cost.tex"), "w").write("\n".join(t2) + "\n")
        open(os.path.join(TAB, "eta_cost.md"), "w").write("\n".join(m2) + "\n")
        q = {"c100_size_fp32": mm(lambda r: r["int8"]["size_MB"]["fp32"]), "c100_size_int8": mm(lambda r: r["int8"]["size_MB"]["int8"]),
             "c100_lat1_fp32": mm(lambda r: r["int8"]["latency_cpu"]["fp32"][0]["p50_ms"]),
             "c100_lat1_int8": mm(lambda r: r["int8"]["latency_cpu"]["int8"][0]["p50_ms"]),
             "c100_top1_fp32": mm(lambda r: r["clean_test_top1"]), "c100_top1_int8": mm(lambda r: r["int8"]["clean_test_top1_int8"])}
        nums["int8_c100"] = q
    nums["int8_r50"] = {k: agg[k] for k in ("size_MB", "lat1_p50_ms", "lat_all_p50_ms", "top1")}
    return nums


def int8_table(nums):
    """INT8 deployment table: size, latency, top-1 (both models) and RTC-FC coverage FP32 vs INT8 (CIFAR)."""
    c = nums.get("cost", {})
    r = c.get("int8_r50")
    rows, md = [], ["| | FP32 | INT8 |", "|---|---|---|"]
    f = lambda d, sc=1.0, nd=2: f"{d['mean'] * sc:.{nd}f} $\\pm$ {d['sd'] * sc:.{nd}f}"
    fm = lambda d, sc=1.0, nd=2: f"{d['mean'] * sc:.{nd}f} +/- {d['sd'] * sc:.{nd}f}"
    if r:
        for lab, key, sc, nd in (("Food ResNet-50: size (MB)", "size_MB", 1, 1), ("Food ResNet-50: latency, batch 1, 1 thread (ms)", "lat1_p50_ms", 1, 1),
                                 ("Food ResNet-50: clean top-1 (\\%)", "top1", 100, 2)):
            rows.append(f"{lab} & {f(r[key]['fp32'], sc, nd)} & {f(r[key]['int8'], sc, nd)} \\\\")
            md.append(f"| {lab.replace(chr(92) * 2, '').replace(chr(92), '')} | {fm(r[key]['fp32'], sc, nd)} | {fm(r[key]['int8'], sc, nd)} |")
    q = c.get("int8_c100")
    if q:
        for lab, a, b, sc, nd in (("CIFAR ResNet-18: size (MB)", "c100_size_fp32", "c100_size_int8", 1, 1),
                                  ("CIFAR ResNet-18: latency, batch 1, 1 thread (ms)", "c100_lat1_fp32", "c100_lat1_int8", 1, 2),
                                  ("CIFAR ResNet-18: clean top-1 (\\%)", "c100_top1_fp32", "c100_top1_int8", 100, 2)):
            A, Bv = {"mean": q[a][0], "sd": q[a][1]}, {"mean": q[b][0], "sd": q[b][1]}
            rows.append(f"{lab} & {f(A, sc, nd)} & {f(Bv, sc, nd)} \\\\")
            md.append(f"| {lab.replace(chr(92) * 2, '').replace(chr(92), '')} | {fm(A, sc, nd)} | {fm(Bv, sc, nd)} |")
    if "c100" in nums and "c100q" in nums:
        a, b = nums["c100"]["src"]["rtc_mse"], nums["c100q"]["src"]["rtc_mse"]
        for lab, key, sc, nd in (("CIFAR regressor shape (no margin): mean coverage", "mean_coverage", 1, 3),
                                 ("CIFAR regressor shape (no margin): worst-condition coverage", "min_coverage", 1, 3),
                                 ("CIFAR regressor shape (no margin): mean set size", "mean_set_size", 1, 2)):
            A = {"mean": float(np.mean(a[key])), "sd": float(np.std(a[key], ddof=1))}
            Bv = {"mean": float(np.mean(b[key])), "sd": float(np.std(b[key], ddof=1))}
            rows.append(f"{lab} & {f(A, sc, nd)} & {f(Bv, sc, nd)} \\\\")
            md.append(f"| {lab.replace('$', '').replace(chr(92) * 2, '').replace(chr(92), '')} | {fm(A, sc, nd)} | {fm(Bv, sc, nd)} |")
    open(os.path.join(TAB, "int8.tex"), "w").write("\n".join(rows) + "\n")
    open(os.path.join(TAB, "int8.md"), "w").write("\n".join(md) + "\n")


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    nums = {}
    for ckpt, tag in (("ft", "r50"), ("ftvit", "vit"), ("c100", "c100"), ("c100q", "c100q")):
        if len(glob.glob(os.path.join(RES, f"curves_{ckpt}_seed*_seed*_testpool.json"))) < 3:
            continue
        if not glob.glob(os.path.join(RES, f"meta_margin_{ckpt}_seed*_testpool.json")):
            continue
        n_src, B, M, C = main_table(ckpt, SRC_ROWS, f"main_src_{tag}", f"{tag}, source model, protocol B, mean +/- sd over 3 seeds")
        kinds = [k for k in ("eta", "src") if k in M[0]["kinds"]]
        nums[tag] = {"src": n_src, "ablation": ablation_table(ckpt, f"ablation_{tag}", kinds),
                     "margins": {k: [M[s]["kinds"][k]["margin"] for s in SEEDS] for k in kinds},
                     "train_family_scores": {k: [M[s]["kinds"][k]["train_family_scores"] for s in SEEDS] for k in kinds},
                     "family_min_coverage_rtcfc": {k: [M[s]["kinds"][k]["summary"]["rtc_fc"]["family_min_coverage"] for s in SEEDS]
                                                   for k in kinds},
                     "tau_D": [B[s]["tau_D"] for s in SEEDS]}
        if "eta" in kinds:
            nums[tag]["eta"], *_ = main_table(ckpt, ETA_ROWS, f"main_eta_{tag}", f"{tag}, ETA-adapted logits, protocol B, mean +/- sd over 3 seeds")
            matching_table(ckpt, f"matching_{tag}")
            try:
                frontier_figure(ckpt, tag, {"r50": "ResNet-50 + ETA, Food-101-C, protocol B",
                                            "vit": "ViT-B/16 + ETA, Food-101-C, protocol B",
                                            "c100": "ResNet-18 + ETA, CIFAR-100-C, protocol B"}[tag])
            except ImportError:
                print("matplotlib not available: figure skipped")
    family_table(nums)
    nums["reliability"] = reliability_table(nums)
    try:
        reliability_figure(nums["reliability"], nums)
    except ImportError:
        pass
    nums["cost"] = cost_tables()
    int8_table(nums)
    json.dump(nums, open(os.path.join(TAB, "numbers.json"), "w"), indent=1)
    print("wrote", TAB, FIG)


if __name__ == "__main__":
    main()
