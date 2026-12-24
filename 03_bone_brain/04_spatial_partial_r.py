import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path

from concurrent.futures import ProcessPoolExecutor

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from scipy.stats import zscore
from statsmodels.stats.multitest import multipletests
from brainsmash.mapgen.base import Base

ROOT = Path(_base)
DATA = Path(_base + "/02_data/26_spatial_maps")
OUT = ROOT / "03_results/11_spatial_maps"
OUT.mkdir(parents=True, exist_ok=True)
N_SURROGATES = 10_000
SEED = 20261130
VARIOGRAM_PERCENTILE = 75


def analyze(task):
    index, metric, x, distance, maps, metadata, spins = task
    rows = []

    masks = {tuple(np.isfinite(maps[c])) for c in maps}
    for subset_index, mask_tuple in enumerate(sorted(masks)):
        mask = np.array(mask_tuple)
        selected = [c for c in maps if np.array_equal(np.isfinite(maps[c]), mask)]
        xx = zscore(x[mask])
        generator = Base(
            xx,
            distance[np.ix_(mask, mask)],
            seed=SEED + index * 10 + subset_index,
            n_jobs=1,
            resample=True,
            pv=VARIOGRAM_PERCENTILE,
        )
        nulls = generator(n=N_SURROGATES, batch_size=100)
        yy = zscore(maps.loc[mask, selected].to_numpy(), axis=0)
        empirical = xx @ yy / len(xx)
        null_r = zscore(nulls, axis=1) @ yy / len(xx)
        p = (1 + (np.abs(null_r) >= np.abs(empirical)).sum(axis=0)) / (N_SURROGATES + 1)
        spin_r = zscore(x[spins[:, mask]], axis=1) @ yy / len(xx)
        p_spin = (1 + (np.abs(spin_r) >= np.abs(empirical)).sum(axis=0)) / (N_SURROGATES + 1)
        observed = generator.compute_smooth_variogram(xx)
        simulated = np.array([generator.compute_smooth_variogram(v) for v in nulls[:200]])
        error = np.sqrt(np.mean((simulated.mean(axis=0) - observed) ** 2)) / np.mean(observed)
        for j, name in enumerate(selected):
            rows.append(
                dict(
                    trait="mean_signed_partial_r_24",
                    cortical_metric=metric,
                    map=name,
                    pearson_r=float(empirical[j]),
                    p_spatial=float(p[j]),
                    p_spin=float(p_spin[j]),
                    n_regions=int(mask.sum()),
                    n_surrogates=N_SURROGATES,
                    monte_carlo_se=float(np.sqrt(p[j] * (1 - p[j]) / (N_SURROGATES + 1))),
                    variogram_relative_rmse=float(error),
                    brainsmash_pv=VARIOGRAM_PERCENTILE,
                    brainsmash_resample=True,
                    spatial_distance="3D Euclidean DKT mid-surface centroids",
                    **metadata.loc[name].to_dict(),
                )
            )
    print("DONE", metric, len(rows), flush=True)
    return rows


def main():
    regions = pd.read_csv(DATA / "dkt62_regions.csv").atlas_label.tolist()
    maps = pd.read_csv(DATA / "normative_maps_dkt62.csv", index_col=0).reindex(regions)
    metadata = pd.read_csv(DATA / "map_metadata.csv").set_index("map")
    distance = np.load(DATA / "dkt62_centroid_euclidean_mm.npy")
    spins = np.load(DATA / "bilateral_spin_indices.npy")
    associations = pd.read_csv(
        ROOT / "03_results/08_brain_associations/02_main_tables/structural_associations.csv"
    )
    tasks, effects = [], []

    for index, metric in [(0, "Cortical area"), (25, "Cortical thickness")]:
        subset = associations[associations.atlas.eq("DKT") & associations.metric.eq(metric)]
        matrix = subset.pivot(index="atlas_label", columns="trait", values="partial_r").reindex(regions)
        mean = matrix.mean(axis=1, skipna=False)
        effects.extend(
            dict(cortical_metric=metric, atlas_label=r, mean_signed_partial_r_24=float(v), n_traits=24)
            for r, v in mean.items()
        )
        tasks.append((index, metric, mean.to_numpy(), distance, maps, metadata, spins))
    pd.DataFrame(effects).to_csv(OUT / "brain_mean_partial_r_maps.csv", index=False, float_format="%.12g")
    with ProcessPoolExecutor(max_workers=2) as pool:
        result = pd.DataFrame([row for rows in pool.map(analyze, tasks) for row in rows])

    for _, group in result.groupby("family"):
        result.loc[group.index, "q_fdr"] = multipletests(group.p_spatial, method="fdr_bh")[1]
        result.loc[group.index, "q_spin_fdr"] = multipletests(group.p_spin, method="fdr_bh")[1]
        result.loc[group.index, "fdr_family_size"] = len(group)
    result["significant_fdr"] = result.q_fdr < 0.05
    result["significant_spin_fdr"] = result.q_spin_fdr < 0.05
    result["significant_both_fdr"] = result.significant_fdr & result.significant_spin_fdr
    result.to_csv(
        OUT / "spatial_associations_mean_signed_partial_r_24.csv", index=False, float_format="%.12g"
    )
    print(
        result.groupby(["cortical_metric", "family"])[
            ["significant_fdr", "significant_spin_fdr", "significant_both_fdr"]
        ]
        .sum()
        .to_string(),
        flush=True,
    )
    print("COMPLETE", len(result), flush=True)


if __name__ == "__main__":
    main()
