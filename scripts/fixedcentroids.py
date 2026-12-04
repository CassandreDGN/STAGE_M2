#!/home/cassandre/.conda/envs/old_protT5_env/bin/python
#SBATCH --job-name=fixedcentroids
#SBATCH --output=/home/cassandre/M2STAGE/log_output/slurm_out/slurm-%J.out --error=/home/cassandre/M2STAGE/log_output/slurm_out/slurm-%J.err

"""
Fixed-Centroid Orthogroup Baseline (`fixedcentroids.py`)

What this script does:
1. Parses orthogroup memberships from `Orthogroups.tsv` and loads ProtT5 sequence embeddings from HDF5 files (L2-normalizing vectors so cosine similarity is a dot product).
2. Computes a single fixed centroid (normalized mean vector) for each orthogroup.
3. Runs a self-assignment check: compares each member sequence against all centroids to see how often it
lands closest to its own orthogroup's centerpoint.
4. Generates summary metrics and an interactive 2D UMAP map of sequences and centroids to visually inspect
cluster structure and where centroid assignment breaks down.
"""

import argparse
from pathlib import Path
import faiss
import h5py
import numpy as np
import pandas as pd
import plotly.express as px
import umap

DEFAULT_ORTHOGROUPS_TSV = Path(
    "/data/cassandre/02_orthofinder_group/Results_Nov27/Orthogroups/Orthogroups.tsv"
)
DEFAULT_H5_DIR = Path("/data/cassandre/03_embeddings")
DEFAULT_OUTPUT_DIR = Path("/data/cassandre/results/fixedcentroids")


def parse_args():
    parser = argparse.ArgumentParser(description="Fixed-Centroid Orthogroup Baseline")
    parser.add_argument(
        "--orthogroups_tsv",
        type=Path,
        default=DEFAULT_ORTHOGROUPS_TSV,
        help="Path to Orthogroups.tsv file",
    )
    parser.add_argument(
        "--h5_dir",
        type=Path,
        default=DEFAULT_H5_DIR,
        help="Path to directory containing HDF5 files",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Path to output directory",
    )
    parser.add_argument(
        "--og_list",
        type=Path,
        default=None,
        help=(
            "Optional path to a text file containing a list of orthogroup IDs to"
            " process (one per line). If not provided, all orthogroups will be"
            " processed."
        ),
    )
    parser.add_argument(
        "--max_ogs",
        type=int,
        default=None,
        help="Optional maximum number of orthogroups to process (useful for quick tests)",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=4096,
        help="Batch size for FAISS search during self-assignment evaluation",
    )
    parser.add_argument(
        "--plot_n_ogs",
        type=int,
        default=50,
        help="Maximum number of orthogroups to include in the 2D UMAP map",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    return parser.parse_args()


def load_og_list(og_list_path: Path | None) -> set[str] | None:
    if og_list_path is None:
        return None
    with open(og_list_path, "r", encoding="utf-8") as f:
        ogs = {line.strip() for line in f if line.strip() and not line.startswith("#")}
    return ogs or None


def parse_orthogroups(
    orthogroups_tsv: Path,
    target_ogs: set[str] | None = None,
    max_ogs: int | None = None,
):
    df = pd.read_csv(orthogroups_tsv, sep="\t")
    proto_cols = [c for c in df.columns if c != "Orthogroup"]
    ogs: dict[str, list[tuple[str, str]]] = {}

    for _, row in df.iterrows():
        og_id = str(row["Orthogroup"]).strip()
        if target_ogs is not None and og_id not in target_ogs:
            continue

        members = []
        for proto_col in proto_cols:
            val = row[proto_col]
            if pd.notna(val) and str(val).strip():
                for g in str(val).split(","):
                    g = g.strip()
                    if g:
                        members.append((str(proto_col).strip(), g))

        if members:
            ogs[og_id] = members

        if max_ogs is not None and max_ogs > 0 and len(ogs) >= max_ogs:
            break

    return ogs


def load_embeddings(ogs, h5_dir):
    handles: dict[Path, h5py.File] = {}
    keys_cache: dict[Path, set[str]] = {}
    embeddings_cache: dict[str, Path | None] = {}

    def get_h5(prot: str) -> Path | None:
        if prot not in embeddings_cache:
            direct = h5_dir / f"{prot}.h5"
            if direct.exists():
                embeddings_cache[prot] = direct
            else:
                matched = sorted(h5_dir.glob(f"{prot}*.h5"))
                embeddings_cache[prot] = matched[0] if matched else None
        return embeddings_cache[prot]

    def get_vec(prot: str, gene: str) -> np.ndarray | None:
        path = get_h5(prot)
        if path is None:
            return None
        if path not in handles:
            handles[path] = h5py.File(path, "r")
            keys_cache[path] = set(handles[path].keys())
        hf, keys = handles[path], keys_cache[path]

        if gene in keys:
            return np.asarray(hf[gene][()], dtype=np.float32)

        acc = gene.split("|")[1] if "|" in gene else gene
        for k in keys:
            if k == acc or f"|{acc}" in k or k.startswith(acc):
                return np.asarray(hf[k][()], dtype=np.float32)
        return None

    og_to_vecs: dict[str, np.ndarray] = {}
    record: list[tuple[str, str, np.ndarray]] = []
    missing = 0

    try:
        for og_id, members in ogs.items():
            found: list[tuple[str, str, np.ndarray]] = []
            for prot, gene in members:
                vec = get_vec(prot, gene)
                if vec is not None and vec.ndim == 1 and vec.size > 0:
                    found.append((prot, gene, vec))
                else:
                    missing += 1

            if found:
                mat = np.ascontiguousarray(
                    np.vstack([v for _, _, v in found]), dtype=np.float32
                )
                faiss.normalize_L2(mat)
                og_to_vecs[og_id] = mat
                for (prot, gene, _), uvec in zip(found, mat):
                    record.append((og_id, f"{prot}|{gene}", uvec))
    finally:
        for hf in handles.values():
            hf.close()

    return og_to_vecs, record, missing


def build_centroids(og_to_vecs):
    og_ids = sorted(og_to_vecs.keys())
    centroids = np.ascontiguousarray(
        np.vstack([og_to_vecs[og].mean(axis=0) for og in og_ids]),
        dtype=np.float32,
    )
    faiss.normalize_L2(centroids)
    return og_ids, centroids


def evaluate_self_assignment(og_ids, centroids, record, chunk_size: int = 4096):
    og_id_to_index = {og_id: idx for idx, og_id in enumerate(og_ids)}
    valid = [
        (og_id, gene, vec) for og_id, gene, vec in record if og_id in og_id_to_index
    ]
    if not valid:
        return pd.DataFrame(
            columns=[
                "Orthogroup",
                "Gene",
                "Assigned_Orthogroup",
                "Correct_Assignment",
                "Top1_Score",
                "Own_Score",
            ]
        )

    X = np.ascontiguousarray(np.vstack([vec for _, _, vec in valid]), dtype=np.float32)
    true_idx = np.array(
        [og_id_to_index[og_id] for og_id, _, _ in valid], dtype=np.int64
    )
    n = len(valid)

    index = faiss.IndexFlatIP(centroids.shape[1])
    index.add(centroids)

    pred_idx = np.empty(n, dtype=np.int64)
    top1_scores = np.empty(n, dtype=np.float32)
    own_scores = np.empty(n, dtype=np.float32)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        scores, labels = index.search(X[s:e], 1)
        pred_idx[s:e] = labels[:, 0]
        top1_scores[s:e] = scores[:, 0]
        own_scores[s:e] = np.sum(X[s:e] * centroids[true_idx[s:e]], axis=1)

    return pd.DataFrame(
        {
            "Orthogroup": [og_id for og_id, _, _ in valid],
            "Gene": [gene for _, gene, _ in valid],
            "Assigned_Orthogroup": [og_ids[idx] for idx in pred_idx],
            "Correct_Assignment": pred_idx == true_idx,
            "Top1_Score": top1_scores,
            "Own_Score": own_scores,
        }
    )


def plot_umap_interactive(
    og_ids,
    centroids,
    record,
    result_df: pd.DataFrame,
    output_dir: Path,
    plot_n_ogs: int = 50,
    seed: int = 42,
):
    if len(og_ids) == 0 or len(result_df) == 0:
        print("No data available for UMAP projection.")
        return

    rng = np.random.default_rng(seed)
    chosen = (
        sorted(
            rng.choice(
                og_ids, size=min(plot_n_ogs, len(og_ids)), replace=False
            ).tolist()
        )
        if len(og_ids) > plot_n_ogs
        else list(og_ids)
    )
    chosen_set = set(chosen)
    og_to_idx = {og: i for i, og in enumerate(og_ids)}

    sub_df = result_df[result_df["Orthogroup"].isin(chosen_set)].copy()
    valid = [
        (og_id, gene, vec) for og_id, gene, vec in record if og_id in chosen_set
    ]

    if len(sub_df) < 4 or len(valid) < 4:
        print("Not enough data points for UMAP projection.")
        return

    X_sub = np.vstack([vec for _, _, vec in valid])
    C_sub = centroids[[og_to_idx[og] for og in chosen]]

    all_vecs = np.vstack([X_sub, C_sub])
    n_neighbors = max(2, min(15, len(all_vecs) - 1))

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="cosine",
        random_state=seed,
    )
    coords_2d = reducer.fit_transform(all_vecs)
    X_2d = coords_2d[: len(X_sub)]
    C_2d = coords_2d[len(X_sub) :]

    seq_plot_df = pd.DataFrame({
        "UMAP_1": X_2d[:, 0],
        "UMAP_2": X_2d[:, 1],
        "Orthogroup": sub_df["Orthogroup"].values,
        "Gene": sub_df["Gene"].values,
        "Assigned_Orthogroup": sub_df["Assigned_Orthogroup"].values,
        "Status": np.where(
            sub_df["Correct_Assignment"].values,
            "Matched own centroid",
            "Closer to another centroid",
        ),
        "Own_Score": np.round(sub_df["Own_Score"].values, 4),
        "Top1_Score": np.round(sub_df["Top1_Score"].values, 4),
    })

    fig = px.scatter(
        seq_plot_df,
        x="UMAP_1",
        y="UMAP_2",
        color="Status",
        color_discrete_map={
            "Matched own centroid": "#2A9D8F",
            "Closer to another centroid": "#E76F51",
        },
        hover_data=[
            "Orthogroup",
            "Gene",
            "Assigned_Orthogroup",
            "Own_Score",
            "Top1_Score",
        ],
        title=f"UMAP Map of Sequences & Fixed Centroids ({len(chosen)} OGs)",
        opacity=0.75,
    )

    fig.add_scatter(
        x=C_2d[:, 0],
        y=C_2d[:, 1],
        mode="markers+text",
        text=chosen,
        textposition="top center",
        textfont=dict(size=9),
        marker=dict(
            symbol="star",
            size=13,
            color="#1D3557",
            line=dict(width=1, color="white"),
        ),
        hovertext=[f"Centroid: {og}" for og in chosen],
        hoverinfo="text",
        name="Fixed centroid",
    )

    fig.update_layout(template="plotly_white", width=950, height=750)
    out_html = output_dir / "centroid_map_umap.html"
    fig.write_html(out_html)
    print(f"Saved interactive UMAP map to {out_html}")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    target_ogs = load_og_list(args.og_list)
    ogs = parse_orthogroups(
        args.orthogroups_tsv, target_ogs=target_ogs, max_ogs=args.max_ogs
    )
    og_to_vecs, records, missing = load_embeddings(ogs, args.h5_dir)
    og_ids, centroids = build_centroids(og_to_vecs)
    res_df = evaluate_self_assignment(
        og_ids, centroids, records, chunk_size=args.chunk_size
    )

    acc = float(res_df["Correct_Assignment"].mean()) if len(res_df) > 0 else 0.0
    own = float(res_df["Own_Score"].mean()) if len(res_df) > 0 else 0.0
    print(
        f"OGs: {len(og_ids)} | Genes: {len(res_df)} | Missing: {missing} | "
        f"Self-acc: {acc:.4f} | Mean own sim: {own:.4f}"
    )

    res_df.to_csv(args.output_dir / "self_assignment_genes.tsv", sep="\t", index=False)
    (
        res_df.groupby("Orthogroup", as_index=False)
        .agg(
            n_genes=("Correct_Assignment", "count"),
            acc=("Correct_Assignment", "mean"),
            mean_own_sim=("Own_Score", "mean"),
        )
        .to_csv(args.output_dir / "self_assignment_per_og.tsv", sep="\t", index=False)
    )
    plot_umap_interactive(
        og_ids,
        centroids,
        records,
        res_df,
        args.output_dir,
        plot_n_ogs=args.plot_n_ogs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()