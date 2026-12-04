# Script Manifest: `orthogroup_cosinesimilarity.py`

* **Script Path:** `/home/cassandre/M2STAGE/scripts/orthogroup_cosinesimilarity.py`
* **Conda Environment:** `old_protT5_env` (`/home/cassandre/.conda/envs/old_protT5_env/bin/python`)
* **Purpose:** Compute intra-orthogroup pairwise cosine similarities from ProtT5 embeddings.

---

## 1. Inputs & Outputs

### Inputs
* **Orthogroup selection (at least one required):**
  * `--og`: One or more orthogroup IDs (space-separated).
  * `--og_list`: Path to a `.txt` file with one orthogroup ID per line.
  * `--all_ogs`: Flag to process all orthogroups found in `--member_tsv`.
* **Data sources:**
  * `--member_tsv`: OrthoFinder wide `Orthogroups.tsv` file or folder of `*.tsv` files (default: `/data/cassandre/02_orthofinder_group/Results_Nov27/Orthogroups/Orthogroups.tsv`).
  * `--h5_dir`: Directory of per-proteome ProtT5 `.h5` embedding files (default: `/data/cassandre/03_embeddings`).
* **Options:**
  * `--topk`: Number of top nearest neighbors to print in Slurm logs (default: `4`; set `<=1` to disable).
  * `--no_plots`: Skip saving per-orthogroup histogram PNGs.

### Outputs (written to `--output_dir`, default `/home/cassandre/M2STAGE/results/og_similarity`)
* **`<output_prefix>_summary.tsv`**: Incrementally appended summary table (`og`, `n_genes`, `n_proteomes`, `n_pairs`, `mean_sim`, `median_sim`, `std_sim`, `min_sim`, `max_sim`, `q25_sim`, `q75_sim`).
* **`<output_prefix>_<og_id>_cosine_similarity_hist.png`**: Pairwise cosine similarity histogram with median and mean lines (omitted if `--no_plots`).

---

## 2. Execution Pipeline & Sanity Checks

```text
[CLI Flags] (--og / --og_list / --all_ogs, --member_tsv, --h5_dir, --output_dir, --output_prefix, --topk, --no_plots)
     │
     ▼
[1. Setup & Target OG Resolution]
     ├── Create --output_dir if missing (os.makedirs(..., exist_ok=True))
     ├── Collect --og + --og_list IDs, preserve order, deduplicate
     └── SANITY CHECK: If no target_ogs AND not --all_ogs -> print & exit
     │
     ▼
[2. Load & Index Orthogroup Members]
     ├── Read --member_tsv (single Orthogroups.tsv or folder of *.tsv files)
     ├── SANITY CHECK: Verify header[0] == "Orthogroup" (else ValueError) & non-empty folder
     ├── Filter rows early to target_set (unless --all_ogs); extract raw_id & acc
     ├── SANITY CHECK: If resulting DataFrame is empty -> print & exit
     ├── If --all_ogs and no explicit target_ogs -> set target_ogs from unique OGs
     └── Group rows by orthogroup ID into `grouped` dict for O(1) lookup
     │
     ▼
[3. Initialize Caches & Protected Block]
     ├── Open `try ... finally:` (guarantees HDF5 handles close even on error/timeout)
     └── Init `h5_handles = {}`, `h5_lookups = {}`, `wrote_header = False`
     │
     ▼
[4. Per-Orthogroup Loop: for og_id in target_ogs]
     ├── SANITY CHECK: Any members for `og_id`? If None/empty -> print skip & next OG
     ├── Group `og_id` members by `proteome`
     │     ├── SANITY CHECK: Is proteome's *.h5 cached? If not, glob `--h5_dir`;
     │     │               if missing -> cache None/{} & skip proteome
     │     ├── Open new `.h5` read-only once & build `key_map` (`h5_handler`)
     │     └── Fetch embedding (`get_embedding_cached`): raw_id -> sp/tr swap -> key_map
     │           └── SANITY CHECK: Embedding found? If None -> print skip & next gene
     │
     ├── SANITY CHECK: At least 2 embeddings collected? If < 2 -> print skip & next OG
     │
     ├── Stack into contiguous (N, D) float32 array `X` & L2-normalize (`faiss.normalize_L2`)
     ├── Optional log: If `args.topk > 1`, run `IndexFlatIP` & print top-(k-1) neighbors
     ├── Compute `cos_sim = np.clip(X @ X.T, -1.0, 1.0)`, diagonal = `1.0`
     ├── Extract upper triangle (`np.triu_indices(N, k=1)`) -> `pair_sims` (unique pairs)
     ├── Compute distribution stats (mean, median, std, min, max, q25, q75)
     ├── Append row to `<output_prefix>_summary.tsv` (header only on first written row)
     └── If not `args.no_plots`: plot histogram with mean/median lines, save PNG, `plt.close(fig)`
     │
     ▼
[5. Cleanup & Exit]
     └── `finally:` closes every open `h5py.File` handle; prints summary path if written