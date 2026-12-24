import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import argparse

import pandas as pd
import torch
from gsMap.config import QuickModeConfig
from gsMap.pipeline.quick_mode import run_quick_mode

ROOT = Path(_base + "/gwas/07_gsmap")
DATA = ROOT / "02_data"
parser = argparse.ArgumentParser()
parser.add_argument("--atlas-id", required=True)
parser.add_argument("--start-step", default="")
parser.add_argument("--stop-step", default="")
args = parser.parse_args()
row = pd.read_csv(DATA / "analysis_atlases.tsv", sep="\t").fillna("").set_index("atlas_id").loc[args.atlas_id]
cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
torch.set_num_threads(cpus)
torch.set_num_interop_threads(1)

options = dict(
    workdir=str(ROOT / "03_results/03_detailed"),
    project_name=args.atlas_id,
    dataset_type="spatial2D",
    h5ad_path=[row.path],
    data_layer=row.data_layer,
    annotation=row.annotation,
    spatial_key=row.spatial_key,
    sumstats_config_file=DATA / "gwas_24.yaml",
    snp_gene_weight_adata_path=DATA / "references/1000g-hc-grch38-v50-eur/snp_gene_weights.h5ad",
    w_ld_dir=DATA / "references/1000g-hc-grch38-v50-eur/w_ld",
    use_gpu=False,
    random_seed=2024,
    itermax=100,
    start_step=args.start_step or row.get("start_step", "") or "find_latent",
    stop_step=args.stop_step or None,
    spatial_neighbors=min(301, int(row.n_spots) - 1),
    homogeneous_neighbors=min(21, int(row.n_spots) - 1),
    n_neighbors=min(10, int(row.n_spots) - 1),
    rank_read_workers=2,
    mkscore_compute_workers=2,
    mkscore_write_workers=1,
    ldsc_share_ld=True,
    ldsc_read_workers=2,
    ldsc_gwas_workers=1,
    ldsc_compute_workers=cpus,
    ldsc_trait_batch_size=4,
    spots_per_chunk_quick_mode=200,
)
if row.species.lower() in ("mouse", "mouse_gene_sym"):
    options.update(
        species="MOUSE_GENE_SYM", homolog_file=DATA / "references/homologs/mouse_human_homologs.txt"
    )
if row.get("expression_data_type") == "noncounts":
    options.update(
        expression_data_type="noncounts",
        no_expression_fraction=True,
        latent_representation_cell=row.latent_representation_cell,
        latent_representation_niche=row.latent_representation_niche or None,
    )
run_quick_mode(QuickModeConfig(**options))
