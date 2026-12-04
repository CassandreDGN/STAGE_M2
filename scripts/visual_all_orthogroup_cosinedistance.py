from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

TSV_PATH = Path("/home/cassandre/M2STAGE/results/og_similarity/all_ogs_summary.tsv")
OUT_DIR = Path("/home/cassandre/M2STAGE/results/og_similarity/figures_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_pub_style():
  plt.rcParams.update({
      "font.family": "sans-serif",
      "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
      "font.size": 10.5,
      "axes.titlesize": 12,
      "axes.titleweight": "bold",
      "axes.labelsize": 10.5,
      "xtick.labelsize": 9.5,
      "ytick.labelsize": 9.5,
      "legend.fontsize": 9,
      "axes.spines.top": False,
      "axes.spines.right": False,
      "axes.grid": True,
      "grid.alpha": 0.25,
      "grid.linestyle": "--",
      "figure.facecolor": "white",
      "axes.facecolor": "white",
      "savefig.dpi": 300,
      "savefig.bbox": "tight",
      "savefig.pad_inches": 0.15,
  })


def load_summary(path: Path) -> pd.DataFrame:
  df = pd.read_csv(path, sep="\t")
  df = df[df["og"] != "og"].copy()

  num_cols = [
      "n_genes",
      "n_proteomes",
      "n_pairs",
      "mean_sim",
      "median_sim",
      "std_sim",
      "min_sim",
      "max_sim",
      "q25_sim",
      "q75_sim",
  ]
  for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

  df["iqr_sim"] = df["q75_sim"] - df["q25_sim"]
  df["skew_diff"] = df["mean_sim"] - df["median_sim"]
  df["size_tier"] = pd.cut(
      df["n_genes"],
      bins=[1, 2, 5, 25, 100, np.inf],
      labels=["2", "3-5", "6-25", "26-100", "100+"],
  )
  return df


def fig1_cohesion_landscape(df: pd.DataFrame):
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

  med = df["median_sim"].dropna()
  mean = df["mean_sim"].dropna()

  bins = np.linspace(0, 1, 41)
  ax1.hist(
      med,
      bins=bins,
      color="#0072B2",
      alpha=0.72,
      edgecolor="white",
      linewidth=0.4,
      label="median_sim",
  )
  ax1.hist(
      mean,
      bins=bins,
      color="#D55E00",
      alpha=0.42,
      edgecolor="white",
      linewidth=0.4,
      label="mean_sim",
  )

  med_val = med.median()
  q25_val, q75_val = med.quantile(0.25), med.quantile(0.75)
  ax1.axvspan(
      q25_val,
      q75_val,
      color="#0072B2",
      alpha=0.08,
      label=f"IQR ({q25_val:.2f}–{q75_val:.2f})",
  )
  ax1.axvline(
      med_val,
      color="#111111",
      ls="--",
      lw=1.6,
      label=f"Median = {med_val:.3f}",
  )

  ax1.set_title("A. Intra-Orthogroup Similarity Distribution")
  ax1.set_xlabel("Pairwise Cosine Similarity")
  ax1.set_ylabel("Number of Orthogroups")
  ax1.set_xlim(0, 1.02)
  ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

  sub = df.dropna(subset=["median_sim", "skew_diff"])
  hb = ax2.hexbin(
      sub["median_sim"],
      sub["skew_diff"],
      gridsize=40,
      mincnt=1,
      cmap="cividis",
      linewidths=0.15,
  )
  ax2.axhline(0, color="#B22222", ls=":", lw=1.3, label="mean = median")
  ax2.set_title("B. Mean vs. Median Asymmetry (Outlier Pull)")
  ax2.set_xlabel("median_sim")
  ax2.set_ylabel("mean_sim − median_sim")
  ax2.set_xlim(0, 1.02)
  cb = fig.colorbar(hb, ax=ax2, pad=0.02)
  cb.set_label("Orthogroup count")
  ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)

  fig.suptitle(
      f"ProtT5 Intra-Orthogroup Cohesion Across {len(df):,} Orthogroups",
      fontsize=13.5,
      fontweight="bold",
      y=1.03,
  )
  fig.text(
      0.01,
      -0.03,
      "Negative mean − median values indicate low-similarity outliers or divergent paralogs pulling the arithmetic mean downward.",
      fontsize=8.5,
      color="#444444",
  )

  out = OUT_DIR / "01_cohesion_landscape.png"
  plt.savefig(out)
  plt.close(fig)
  print("Saved:", out)


def fig2_scale_and_cohesion(df: pd.DataFrame):
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), dpi=300)

  genes = df["n_genes"].dropna()
  genes = genes[genes > 0]
  log_bins = np.logspace(np.log10(genes.min()), np.log10(genes.max()), 42)
  ax1.hist(
      genes,
      bins=log_bins,
      color="#2A7B88",
      edgecolor="white",
      linewidth=0.4,
      alpha=0.9,
  )
  ax1.set_xscale("log")

  for cutoff, lbl in [(5, "5"), (25, "25"), (100, "100")]:
    ax1.axvline(cutoff, color="#444444", ls="--", lw=1.0, alpha=0.7)
    ax1.text(
        cutoff * 1.08,
        ax1.get_ylim()[1] * 0.88,
        lbl,
        fontsize=8.5,
        color="#333333",
    )

  ax1.set_title("A. Orthogroup Size Distribution (Log Scale)")
  ax1.set_xlabel("Number of Genes per Orthogroup (n_genes)")
  ax1.set_ylabel("Number of Orthogroups")
  ax1.xaxis.set_major_formatter(mticker.ScalarFormatter())

  tier_df = df.dropna(subset=["size_tier", "median_sim"])
  tiers = ["2", "3-5", "6-25", "26-100", "100+"]
  grouped = [
      tier_df.loc[tier_df["size_tier"] == t, "median_sim"].values for t in tiers
  ]

  bp = ax2.boxplot(
      grouped,
      positions=np.arange(len(tiers)),
      widths=0.52,
      patch_artist=True,
      showfliers=False,
      medianprops=dict(color="#111111", linewidth=1.8),
      whiskerprops=dict(color="#333333", linewidth=1.1),
      capprops=dict(color="#333333", linewidth=1.1),
  )
  palette = ["#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]
  for patch, col in zip(bp["boxes"], palette):
    patch.set_facecolor(col)
    patch.set_alpha(0.65)
    patch.set_edgecolor("#222222")

  medians_by_tier = [np.nanmedian(g) for g in grouped]
  ax2.plot(
      np.arange(len(tiers)),
      medians_by_tier,
      marker="o",
      color="#111111",
      lw=1.5,
      ms=5,
      label="Tier median",
  )

  for idx, g in enumerate(grouped):
    ax2.text(
        idx,
        -0.06,
        f"n={len(g):,}",
        ha="center",
        va="top",
        fontsize=8,
        color="#444444",
    )

  ax2.set_xticks(np.arange(len(tiers)))
  ax2.set_xticklabels(tiers)
  ax2.set_ylim(-0.02, 1.05)
  ax2.set_title("B. Cohesion Across Orthogroup Size Tiers")
  ax2.set_xlabel("Size Tier (n_genes; outliers hidden for clarity)")
  ax2.set_ylabel("median_sim")
  ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)

  fig.suptitle(
      "Orthogroup Scale vs. Internal Embedding Cohesion",
      fontsize=13.5,
      fontweight="bold",
      y=1.03,
  )
  fig.text(
      0.01,
      -0.06,
      "Larger orthogroups exhibit lower median similarity and wider lower quartiles due to multi-species divergence and paralog expansion.",
      fontsize=8.5,
      color="#444444",
  )

  out = OUT_DIR / "02_scale_and_cohesion.png"
  plt.savefig(out)
  plt.close(fig)
  print("Saved:", out)


def fig3_dispersion_and_tail_risk(df: pd.DataFrame):
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), dpi=300)

  multi = df[(df["n_pairs"] >= 2)].dropna(subset=["median_sim", "std_sim"])
  hb = ax1.hexbin(
      multi["median_sim"],
      multi["std_sim"],
      gridsize=38,
      mincnt=1,
      cmap="magma",
      linewidths=0.15,
  )
  ax1.axvline(
      0.5, color="#7FE5F0", ls="--", lw=1.2, label="Low cohesion (< 0.50)"
  )
  ax1.set_title("A. Standard Deviation vs. Median (n_pairs ≥ 2)")
  ax1.set_xlabel("median_sim")
  ax1.set_ylabel("std_sim")
  ax1.set_xlim(0, 1.02)
  cb = fig.colorbar(hb, ax=ax1, pad=0.02)
  cb.set_label("Orthogroup count")
  ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

  iqr_df = df[(df["n_genes"] > 0)].dropna(subset=["n_genes", "iqr_sim"])
  hb2 = ax2.hexbin(
      np.log10(iqr_df["n_genes"]),
      iqr_df["iqr_sim"],
      gridsize=38,
      mincnt=1,
      cmap="inferno",
      linewidths=0.15,
  )
  ax2.set_title("B. Interquartile Spread (Q75 − Q25) vs. Group Size")
  ax2.set_xlabel("log10(n_genes)")
  ax2.set_ylabel("iqr_sim (q75_sim − q25_sim)")
  cb2 = fig.colorbar(hb2, ax=ax2, pad=0.02)
  cb2.set_label("Orthogroup count")

  low_coh_count = (df["median_sim"] < 0.5).sum()
  fig.suptitle(
      "Internal Dispersion & Low-Cohesion Orthogroup Diagnostics",
      fontsize=13.5,
      fontweight="bold",
      y=1.03,
  )
  fig.text(
      0.01,
      -0.03,
      f"Excluding 1-pair groups (where std_sim = 0 by definition) isolates true internal spread; {low_coh_count:,} OGs have median_sim < 0.50.",
      fontsize=8.5,
      color="#444444",
  )

  out = OUT_DIR / "03_dispersion_and_tail_risk.png"
  plt.savefig(out)
  plt.close(fig)
  print("Saved:", out)


def fig4_centroid_readiness_map(df: pd.DataFrame):
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

  prot_df = df[(df["n_genes"] > 0) & (df["n_proteomes"] > 0)].dropna(
      subset=["n_genes", "n_proteomes"]
  )
  lx = np.log10(prot_df["n_genes"])
  ly = np.log10(prot_df["n_proteomes"])
  hb = ax1.hexbin(
      lx, ly, gridsize=35, mincnt=1, cmap="viridis", linewidths=0.15
  )

  max_lim = max(lx.max(), ly.max()) * 1.04
  ax1.plot(
      [0, max_lim],
      [0, max_lim],
      color="#FF595E",
      ls="--",
      lw=1.3,
      label="1 gene / proteome",
  )
  ax1.set_title("A. Proteome Breadth vs. Orthogroup Size")
  ax1.set_xlabel("log10(n_genes)")
  ax1.set_ylabel("log10(n_proteomes)")
  cb = fig.colorbar(hb, ax=ax1, pad=0.02)
  cb.set_label("Orthogroup count")
  ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

  tiers = ["2", "3-5", "6-25", "26-100", "100+"]
  sub = df.dropna(subset=["size_tier", "median_sim"]).copy()
  sub["cohesion_band"] = pd.cut(
      sub["median_sim"],
      bins=[-np.inf, 0.6, 0.8, 1.01],
      labels=["Low (<0.60)", "Moderate (0.60–0.80)", "High (≥0.80)"],
  )
  ctab = (
      pd.crosstab(sub["size_tier"], sub["cohesion_band"], normalize="index")
      * 100.0
  )
  ctab = ctab.reindex(tiers)

  bottom = np.zeros(len(tiers))
  band_colors = {
      "High (≥0.80)": "#2A9D8F",
      "Moderate (0.60–0.80)": "#E9C46A",
      "Low (<0.60)": "#E76F51",
  }
  for band in ["High (≥0.80)", "Moderate (0.60–0.80)", "Low (<0.60)"]:
    vals = ctab[band].fillna(0).values
    ax2.bar(
        tiers,
        vals,
        bottom=bottom,
        width=0.55,
        color=band_colors[band],
        edgecolor="white",
        linewidth=0.5,
        label=band,
    )
    bottom += vals

  ax2.set_ylim(0, 100)
  ax2.set_title("B. Cohesion Regime Share Within Each Size Tier")
  ax2.set_xlabel("Size Tier (n_genes)")
  ax2.set_ylabel("Share of Orthogroups (%)")
  ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

  fig.suptitle(
      "Taxonomic Breadth & Centroid Representation Readiness",
      fontsize=13.5,
      fontweight="bold",
      y=1.03,
  )
  fig.text(
      0.01,
      -0.03,
      "Points below the dashed line indicate multi-copy/paralog expansions within proteomes; high-cohesion tiers favor clean centroid baselines.",
      fontsize=8.5,
      color="#444444",
  )

  out = OUT_DIR / "04_centroid_readiness_map.png"
  plt.savefig(out)
  plt.close(fig)
  print("Saved:", out)


def main():
  set_pub_style()
  df = load_summary(TSV_PATH)
  fig1_cohesion_landscape(df)
  fig2_scale_and_cohesion(df)
  fig3_dispersion_and_tail_risk(df)
  fig4_centroid_readiness_map(df)
  print(f"All 4 figures saved in: {OUT_DIR}")


if __name__ == "__main__":
  main()