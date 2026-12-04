from pathlib import Path
import pandas as pd

MISSING_TSV = Path("/data/cassandre/missing_72_genes.tsv")
FASTA_DIR = Path("/data/cassandre/02_orthofinder_group")  # <-- adjust to where your proteome .fa/.fasta files live

missing_df = pd.read_csv(MISSING_TSV, sep="\t")
target_ids = set(missing_df["gene_id"])

lengths = {}
for fa in sorted(FASTA_DIR.rglob("*")):
    if fa.suffix.lower() not in {".fa", ".fasta", ".faa"}:
        continue
    header = None
    seq_len = 0
    with fa.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None and header in target_ids:
                    lengths[header] = seq_len
                header = line[1:].split()[0]
                seq_len = 0
            else:
                seq_len += len(line)
        if header is not None and header in target_ids:
            lengths[header] = seq_len

missing_df["aa_length"] = missing_df["gene_id"].map(lengths)
print(missing_df.sort_values("aa_length", ascending=False).to_string(index=False))