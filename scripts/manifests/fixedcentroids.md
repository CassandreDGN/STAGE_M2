# Script Manifest: `fixedcentroids.py`

- **Script Path:** `/home/cassandre/M2STAGE/scripts/fixedcentroids.py`
- **Conda Environment:** `old_protT5_env` (`/home/cassandre/.conda/envs/old_protT5_env/bin/python`)
- **Purpose:** Build fixed L2-normalized orthogroup centroids from ProtT5 sequence embeddings using FAISS, evaluate in-sample self-assignment against all centroids, and generate an interactive 2D UMAP map of a curated orthogroup subset.

---

## 1. Inputs & Outputs

### Inputs
- **Orthogroup selection (optional filters):**
  - `--og_list`: Path to a `.txt` file containing one orthogroup ID per line (lines starting with `#` or blank lines are ignored; if omitted, all orthogroups in `--orthogroups_tsv` are considered).
  - `--max_ogs`: Optional cap on the number of orthogroups to process (useful for quick test runs).
- **Data sources:**
  - `--orthogroups_tsv`: OrthoFinder wide `Orthogroups.tsv` table (default: `/data/cassandre/02_orthofinder_group/Results_Nov27/Orthogroups/Orthogroups.tsv`).
  - `--h5_dir`: Directory of per-proteome ProtT5 `.h5` embedding files (default: `/data/cassandre/03_embeddings`).
- **Options:**
  - `--chunk_size`: Number of query gene vectors per batch during FAISS search (default: `4096`).
  - `--plot_n_ogs`: Maximum number of orthogroups included in the 2D UMAP map (default: `50`).
  - `--seed`: Random seed for subset sampling and UMAP reproducibility (default: `42`).

### Outputs (written to `--output_dir`, default `/data/cassandre/results/fixedcentroids`)
- **`self_assignment_genes.tsv`**: Per-sequence self-assignment table (`Orthogroup`, `Gene`, `Assigned_Orthogroup`, `Correct_Assignment`, `Top1_Score`, `Own_Score`).
- **`self_assignment_per_og.tsv`**: Per-orthogroup summary table (`Orthogroup`, `n_genes`, `acc`, `mean_own_sim`).
- **`centroid_map_umap.html`**: Interactive 2D UMAP scatter map (`plotly.express` + star centroid overlay) projecting sequence embeddings (colored by whether they matched their own centroid) alongside fixed orthogroup centroids with hover details.

---

## 2. Execution Pipeline & Sanity Checks

```text
[CLI Flags] (--orthogroups_tsv, --h5_dir, --output_dir, --og_list, --max_ogs, --chunk_size, --plot_n_ogs, --seed)
     │
     ▼
[1. Setup & Target OG Filtering]
     ├── Create --output_dir if missing (mkdir(parents=True, exist_ok=True))
     ├── Load optional `--og_list` IDs into `target_ogs` set
     └── Parse `--orthogroups_tsv`, split comma-separated genes per proteome column,
         apply `target_ogs` filter & `max_ogs` cap -> `ogs` dict
     │
     ▼
[2. Load & L2-Normalize Embeddings (`load_embeddings`)]
     ├── Open `try ... finally:` (ensures all `h5py.File` handles close cleanly)
     ├── Init caches: `handles = {}`, `keys_cache = {}`, `embeddings_cache = {}`
     ├── Per-orthogroup / per-member lookup (`get_vec` -> `get_h5`):
     │     ├── SANITY CHECK: Proteome `.h5` found? If None -> return None
     │     ├── Open `.h5` read-only once & cache dataset keys
     │     ├── Match exact `gene` key or fallback accession (`split("|")[1]`)
     │     └── SANITY CHECK: Vector not None, 1D, and non-empty?
     │           ├── Yes -> append `(prot, gene, vec)` to `found`
     │           └── No  -> increment `missing` counter
     ├── Stack valid vectors into contiguous `float32` array `mat` & run `faiss.normalize_L2(mat)`
     ├── Store `og_to_vecs[og_id] = mat` and append `(og_id, f"{prot}|{gene}", uvec)` to `record`
     └── `finally:` closes all open HDF5 file handles
     │
     ▼
[3. Build Fixed Centroids (`build_centroids`)]
     ├── Sort orthogroup IDs (`og_ids = sorted(og_to_vecs.keys())`)
     ├── Average unit member vectors per orthogroup (`og_to_vecs[og].mean(axis=0)`)
     └── Stack into contiguous `float32` matrix & run `faiss.normalize_L2(centroids)`
     │
     ▼
[4. FAISS Self-Assignment Check (`evaluate_self_assignment`)]
     ├── SANITY CHECK: Any valid records in `og_ids`? If empty -> return empty DataFrame
     ├── Build `faiss.IndexFlatIP(centroids.shape[1])` and add `centroids`
     ├── Search `X` against `index` (`k=1`) in slices of `--chunk_size` (dot product == cosine similarity)
     ├── Compute `Own_Score` via row-wise dot product with each gene's true centroid
     └── Compare `pred_idx == true_idx` -> `Correct_Assignment` boolean flag
     │
     ▼
[5. Save Tables & Plot Interactive 2D UMAP Subset (`plot_umap_interactive`)]
     ├── Print summary metrics (`OGs`, `Genes`, `Missing`, `Self-acc`, `Mean own sim`)
     ├── Write `self_assignment_genes.tsv` and `self_assignment_per_og.tsv`
     └── SANITY CHECK: Enough OGs, results, and subset points (>= 4)?
           ├── Yes -> sample up to `--plot_n_ogs`, fit cosine UMAP on combined subset
           │          sequences + centroids, write `centroid_map_umap.html`
           └── No  -> print skip notice and exit cleanly
```