#!/home/cassandre/.conda/envs/old_protT5_env/bin/python
#SBATCH --job-name=cosinesimilarity
#SBATCH --output=/home/cassandre/M2STAGE/log_output/slurm_out/slurm-%J.out --error=/home/cassandre/M2STAGE/log_output/slurm_out/slurm-%J.err

import argparse  
import glob  
import os  
import faiss  
import h5py  
import matplotlib.pyplot as plt  
import numpy as np 
import pandas as pd  
import seaborn as sns  


def parse_args():
  parser = argparse.ArgumentParser(
      description="Compute intra-orthogroup cosine similarity"
  )
  parser.add_argument(
      "--og",
      nargs="*",
      default=None,
      help="One or more Orthogroup IDs",  
  )
  parser.add_argument(
      "--og_list",
      default=None,
      help="Text file with one Orthogroup ID per line",
  )
  parser.add_argument(
      "--all_ogs",
      action="store_true",
      help="Process all orthogroups in orthogroups_tsv",  
  )
  parser.add_argument(
      "--h5_dir",
      default="/data/cassandre/03_embeddings",
      help="Directory containing h5 files",
  )
  parser.add_argument(
      "--orthogroups_tsv",
      default="/data/cassandre/02_orthofinder_group/Results_Nov27/Orthogroups/Orthogroups.tsv",
      help="OrthoFinder Orthogroups.tsv file or folder of TSVs",
  )
  parser.add_argument(
      "--output_dir",
      default="/home/cassandre/M2STAGE/results/og_similarity",
      help="Directory to save output",
  )
  parser.add_argument(
      "--output_prefix", required=True, help="Prefix for output files"
  )
  parser.add_argument(
      "--topk",
      type=int,
      default=4,
      help="Top-k nearest neighbors to print (set <=1 to disable)",
  )
  parser.add_argument(
      "--no_plots",
      action="store_true",
      help="Skip saving histogram PNGs (only write summary TSV)",
  )
  return parser.parse_args()


# Extract the  accession for later 
def extract_acc(raw_id):
  parts = raw_id.split("|")
  return parts[1] if len(parts) >= 2 else raw_id


def parse_single_tsv(tsv_path, target_set=None):
  #parse the tsv, looks at the header then excracts the orthogroup, proteome, raw_id and accession for each 
  rows = []
  with open(tsv_path, "r") as f:
    header = f.readline().rstrip("\n").split("\t")
    if header[0] != "Orthogroup":
      raise ValueError(
          f"Expected OrthoFinder TSV starting with 'Orthogroup' in {tsv_path},"
          f" got '{header[0]}'"
      )
    proteomes = header[1:] 

    for line in f:
      parts = line.rstrip("\n").split("\t")
      og_id = parts[0]
      if target_set is not None and og_id not in target_set:
        continue
      for prot, cell in zip(proteomes, parts[1:]):
        if not cell:
          continue  
      
        for raw_id in cell.split(", "):
          raw_id = raw_id.strip()
          if raw_id:
            rows.append((og_id, prot, raw_id, extract_acc(raw_id)))

  return pd.DataFrame(rows, columns=["og", "proteome", "raw_id", "acc"])


def load_members(member_path, target_ogs):
  # Load members of orthogroups cause i wanted the script to be efficient 
  target_set = set(target_ogs) if target_ogs else None
  if os.path.isdir(member_path):
    files = sorted(glob.glob(os.path.join(member_path, "*.tsv")))
    if not files:
      raise FileNotFoundError(f"No .tsv files found in {member_path}")
    dfs = [parse_single_tsv(f, target_set) for f in files]
    return pd.concat(dfs, ignore_index=True)
  return parse_single_tsv(member_path, target_set)


def h5_handler(hf):
  # Build a dictionnary to link h5 key to the accession 
  lookup = {}
  for k in hf.keys():
    lookup[k] = k
    parts = k.split("|")
    if len(parts) >= 2:
      lookup.setdefault(parts[1], k)  # Accession (e.g., Q7DDQ7)
    if len(parts) >= 3:
      lookup.setdefault(parts[2], k)  # Entry name (e.g., Q7DDQ7_NEIMB)
  return lookup


def get_embedding_cached(hf, key_map, raw_id, acc):
  # Get the embedding for a id or an acess depends cause theres multiple options
  if raw_id in hf:
    key = raw_id
  elif raw_id.startswith("sp|") and ("tr|" + raw_id[3:]) in hf:
    key = "tr|" + raw_id[3:]
  elif raw_id.startswith("tr|") and ("sp|" + raw_id[3:]) in hf:
    key = "sp|" + raw_id[3:]
  else:
    entry = raw_id.split("|")[-1] if "|" in raw_id else raw_id
    key = key_map.get(acc) or key_map.get(entry)

  if key is None:
    return None
  return np.asarray(hf[key][()], dtype=np.float32).ravel()


def append_summary_row(row_dict, summary_path, write_header):
  # Convert one OG's summary dict to a 1-row DataFrame and append to disk immediately in case it crashes or times out
  df_row = pd.DataFrame([row_dict])
  df_row.to_csv(
      summary_path,
      sep="\t",
      index=False,
      mode="w" if write_header else "a",  # Overwrite on first row, append after
      header=write_header,  # Only write column names once at the top
)


def main():
  args = parse_args()
  os.makedirs(args.output_dir, exist_ok=True)
  summary_path = os.path.join(args.output_dir, f"{args.output_prefix}_summary.tsv")

  # Merge orthogroup IDs from --og and --og_list into a single list of unique values in case someone does both idk people are weird
  target_ogs = []
  if args.og:
    target_ogs.extend(args.og)
  if args.og_list:
    with open(args.og_list) as f:
      target_ogs.extend([line.strip() for line in f if line.strip()])
  target_ogs = list(dict.fromkeys(target_ogs))

  if not target_ogs and not args.all_ogs:
    print("Specify --og, --og_list, or --all_ogs. Exiting.") #check in case the user did not specify any orthogroup to process cause they could yk
    return

  df = load_members(args.orthogroups_tsv, None if args.all_ogs else target_ogs) #really just get the ones we need 
  if df.empty:
    print("No matching orthogroup members found. Exiting.")
    return

  if args.all_ogs and not target_ogs:
    target_ogs = df["og"].unique().tolist()

  grouped = {og_id: grp for og_id, grp in df.groupby("og")}
  h5_handles = {}  # Cache open h5py.File objects by proteome ID
  h5_lookups = {}  # Cache key lookup dicts by proteome ID
  wrote_header = False

  try: #here we 
    for og_id in target_ogs:
      df_kept = grouped.get(og_id) #do a quick check to see if the orthogroup is in the dataframe and if not skip it
      if df_kept is None or df_kept.empty:
        print(f"[{og_id}] No members found. Skipping.")
        continue
      df_kept = df_kept.reset_index(drop=True)

      embeddings, kept = [], []
      # Group by proteome so we only touch each species' .h5 file once per OG
      for prot, group in df_kept.groupby("proteome"):
        if prot not in h5_handles:
          match = sorted(glob.glob(os.path.join(args.h5_dir, f"*{prot}*.h5")))
          if not match:
            print(
                f"[{og_id}] No h5 file found for proteome {prot}. Skipping."
            )
            h5_handles[prot] = None
            h5_lookups[prot] = {}
            continue
          # Open with a 64 MB chunk cache and reuse across all remaining OGs
          hf = h5py.File(match[0], "r")
          h5_handles[prot] = hf
          h5_lookups[prot] = h5_handler(hf)

        hf = h5_handles[prot]
        if hf is None:
          continue
        key_map = h5_lookups[prot]

        for _, row in group.iterrows():
          emb = get_embedding_cached(hf, key_map, row["raw_id"], row["acc"])
          if emb is not None:
            embeddings.append(emb)
            kept.append(row)
          else:
            print(
                f"[{og_id}] Embedding not found for {row['raw_id']}. Skipping."
            )

      # Need at least 2 vectors to form a pairwise comparison like if theres only one its kinda useless 
      if len(embeddings) < 2:
        print(f"[{og_id}] Not enough embeddings found. Skipping.")
        continue

      df_kept = pd.DataFrame(kept).reset_index(drop=True)

      # Stack into contiguous (N, D) float32 matrix and L2-normalize each row to unit length
      X = np.ascontiguousarray(np.vstack(embeddings), dtype=np.float32)
      faiss.normalize_L2(X)

      if args.topk > 1:
        k = min(args.topk, len(X))
        index = faiss.IndexFlatIP(X.shape[1])
        index.add(X)
        sims, idxs = index.search(X, k)
        print(f"\n[{og_id}] Cosine similarity top-{k - 1} nearest neighbors:")
        for i in range(len(df_kept)):
          neighbors = [
              f"{df_kept.loc[j, 'acc']}({s:.3f})"
              for j, s in zip(idxs[i][1:], sims[i][1:])
          ]
          print(f"{df_kept.loc[i, 'acc']} -> {', '.join(neighbors)}")

      # Full N x N cosine similarity matrix (since rows of X are already unit-norm)
      cos_sim = np.clip(X @ X.T, -1.0, 1.0)
      np.fill_diagonal(cos_sim, 1.0)

      # Extract strictly upper-triangle indices (i < j) so each unique pair is counted once
      iu, ju = np.triu_indices(len(df_kept), k=1)
      pair_sims = cos_sim[iu, ju]

      med = float(np.median(pair_sims))
      mean = float(np.mean(pair_sims))

      summary_row = {
          "og": og_id,
          "n_genes": len(df_kept),
          "n_proteomes": df_kept["proteome"].nunique(),
          "n_pairs": len(pair_sims),
          "mean_sim": round(mean, 4),
          "median_sim": round(med, 4),
          "std_sim": round(float(np.std(pair_sims)), 4),
          "min_sim": round(float(np.min(pair_sims)), 4),
          "max_sim": round(float(np.max(pair_sims)), 4),
          "q25_sim": round(float(np.percentile(pair_sims, 25)), 4),
          "q75_sim": round(float(np.percentile(pair_sims, 75)), 4),
      }
      append_summary_row(summary_row, summary_path, write_header=not wrote_header)
      wrote_header = True

      # Save pairwise cosine similarity histogram unless --no_plots is passed
      if not args.no_plots:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(
            pair_sims,
            bins=20,
            binrange=(0, 1),
            stat="count",
            color="teal",
            ax=ax,
        )
        ax.axvline(
            med, color="crimson", linestyle="--", label=f"Médiane : {med:.3f}"
        )
        ax.axvline(
            mean, color="orange", linestyle=":", label=f"Moyenne : {mean:.3f}"
        )
        ax.set_xlim(0, 1)
        ax.set_xlabel("Cosine Similarity")
        ax.set_ylabel("Number of pairs")
        ax.set_title(
            f"Pairwise Cosine Similarity — {og_id} ({len(df_kept)} genes,"
            f" {len(pair_sims)} pairs)"
        )
        ax.legend()
        plt.tight_layout()

        hist_path = os.path.join(
            args.output_dir,
            f"{args.output_prefix}_{og_id}_cosine_similarity_hist.png",
        )
        plt.savefig(hist_path, dpi=300)
        plt.close(fig)  # Free figure memory during batch loops
        print(f"Histogram saved to {hist_path}")

  finally:
    # Always close open HDF5 file descriptors even if an error or timeout occurs
    for hf in h5_handles.values():
      if hf is not None:
        hf.close()

  if wrote_header:
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
  main()