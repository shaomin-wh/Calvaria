#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests

ROOT = Path(_base + "/03_results/10_protein_associations/protein_enrichment")
DATA, OUT = Path(_base) / "inputs/enrichment", ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
background = pd.read_csv(DATA / "background_genes.csv")
targets = pd.read_csv(DATA / "target_genes.csv")
libraries = json.loads((DATA / "libraries.json").read_text())
B, T = set(background.ensembl_gene_id), set(targets.ensembl_gene_id)
names = background.set_index("ensembl_gene_id").approved_symbol.to_dict()
N, n = len(B), len(T)
tables = {}
for library, gene_sets in libraries.items():
    rows = []
    for term, entry in gene_sets.items():
        G = set(entry["genes"])
        measured, hits = G & B, G & T
        K, k = len(measured), len(hits)

        a, b, c, d = k, n - k, K - k, N - n - K + k
        odds = a * d / (b * c) if b * c else (np.inf if a * d else np.nan)
        rows.append(
            {
                "library": library,
                "term": term,
                "gene_set_size_full": len(G),
                "background_n": N,
                "target_n": n,
                "background_in_set": K,
                "overlap": k,
                "gene_ratio": k / n,
                "gene_ratio_text": f"{k}/{n}",
                "background_ratio": K / N,
                "background_ratio_text": f"{K}/{N}",
                "fold_enrichment": (k / n) / (K / N) if K else np.nan,
                "odds_ratio": odds,
                "p": hypergeom.sf(k - 1, N, K, n) if K else np.nan,
                "tested": K > 0,
                "hit_genes": ";".join(sorted(names[g] for g in hits)),
                "hit_ensembl": ";".join(sorted(hits)),
                "background_genes_in_set": ";".join(sorted(names[g] for g in measured)),
                "set_url": entry["url"],
            }
        )
    table = pd.DataFrame(rows)
    tested = table.tested
    table.loc[tested, "p_fdr"] = multipletests(table.loc[tested, "p"], method="fdr_bh")[1]
    table.loc[tested, "p_bonferroni"] = np.minimum(table.loc[tested, "p"] * tested.sum(), 1.0)
    table["correction_scope"] = "all testable terms within " + library
    table = table.sort_values(["p_fdr", "p", "term"], na_position="last")
    table.to_csv(OUT / f"{library}_all_results.csv", index=False, float_format="%.12e")
    tables[library] = table
all_results = pd.concat(tables.values(), ignore_index=True)
all_results.to_csv(OUT / "all_enrichment_results.csv.gz", index=False, float_format="%.12e")
