import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path

from concurrent.futures import ProcessPoolExecutor

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from scipy.stats import zscore
from statsmodels.stats.multitest import multipletests
from brainsmash.mapgen.base import Base

ROOT = Path(_base)
DATA = ROOT / "02_data/26_spatial_maps"
OUT = ROOT / "03_results/11_spatial_maps"
BRAIN = ROOT / "03_results/08_brain_associations/02_main_tables/structural_associations.csv"
N_SURROGATES = 10_000
SEED = 20261130
WORKERS = 8
VARIOGRAM_PERCENTILE = 75


def spin_indices(regions):

    spheres = DATA / "source/neuromaps/atlases/fsaverage"
    centers = []
    for hemisphere, hemi in [("L", "lh"), ("R", "rh")]:
        xyz = nib.load(spheres / f"tpl-fsaverage_den-10k_hemi-{hemisphere}_sphere.surf.gii").agg_data()[0]
        labels = nib.load(DATA / f"{hemi}.DKT62.fsaverage5.label.gii").agg_data()
        ids = pd.read_csv(DATA / "dkt62_regions.csv").query("hemisphere == @hemisphere").id
        c = np.array([xyz[labels == i].mean(axis=0) for i in ids])
        centers.append(c / np.linalg.norm(c, axis=1, keepdims=True))
    rotations = Rotation.random(N_SURROGATES, random_state=SEED).as_matrix()
    permutations = np.empty((N_SURROGATES, 62), dtype=np.int16)
    reflection = np.diag([-1, 1, 1])
    for i, rotation in enumerate(rotations):
        for h, matrix in enumerate([rotation, reflection @ rotation @ reflection]):
            _, match = linear_sum_assignment(cdist(centers[h], centers[h] @ matrix.T))
            permutations[i, h * 31 : (h + 1) * 31] = match + h * 31
    assert (np.sort(permutations, axis=1) == np.arange(62)).all()
    np.save(DATA / "bilateral_spin_indices.npy", permutations)
    return permutations


def effect_maps(regions):
    associations = pd.read_csv(BRAIN)
    rows = []
    for metric in ["Cortical area", "Cortical thickness"]:
        subset = associations[(associations.atlas == "DKT") & (associations.metric == metric)]
        matrix = subset.pivot(index="atlas_label", columns="trait", values="beta").reindex(regions)
        assert matrix.shape == (62, 24) and matrix.notna().all().all()

        matrix["mean_signed_beta_24"] = matrix.mean(axis=1)
        for trait in ["mean_signed_beta_24"] + subset.trait.drop_duplicates().tolist():
            for region, value in matrix[trait].items():
                rows.append(dict(trait=trait, cortical_metric=metric, atlas_label=region, beta=value))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "brain_effect_maps.csv", index=False)
    return result


def analyze(task):

    index, trait, metric, x, distance, maps, metadata, spins = task
    results, variograms = [], []

    masks = {tuple(np.isfinite(maps[c])) for c in maps}
    for subset_index, mask_tuple in enumerate(sorted(masks)):
        mask = np.array(mask_tuple)
        selected = [c for c in maps if np.array_equal(np.isfinite(maps[c]), mask)]
        xx = zscore(x[mask])
        dd = distance[np.ix_(mask, mask)]
        generator = Base(
            xx, dd, seed=SEED + index * 10 + subset_index, n_jobs=1, resample=True, pv=VARIOGRAM_PERCENTILE
        )
        nulls = generator(n=N_SURROGATES, batch_size=100)
        yy = zscore(maps.loc[mask, selected].to_numpy(), axis=0)
        empirical = xx @ yy / len(xx)
        null_r = zscore(nulls, axis=1) @ yy / len(xx)

        p = (1 + (np.abs(null_r) >= np.abs(empirical)).sum(axis=0)) / (N_SURROGATES + 1)
        spin_r = zscore(x[spins[:, mask]], axis=1) @ yy / len(xx)
        p_spin = (1 + (np.abs(spin_r) >= np.abs(empirical)).sum(axis=0)) / (N_SURROGATES + 1)
        for j, name in enumerate(selected):
            record = metadata.loc[name].to_dict()
            results.append(
                dict(
                    trait=trait,
                    cortical_metric=metric,
                    map=name,
                    pearson_r=float(empirical[j]),
                    p_spatial=float(p[j]),
                    p_spin=float(p_spin[j]),
                    n_regions=int(mask.sum()),
                    n_surrogates=N_SURROGATES,
                    monte_carlo_se=float(np.sqrt(p[j] * (1 - p[j]) / (N_SURROGATES + 1))),
                    **record,
                )
            )

        observed, bins = generator.compute_smooth_variogram(xx, return_h=True)
        simulated = np.array([generator.compute_smooth_variogram(v) for v in nulls[:200]])
        average = simulated.mean(axis=0)
        error = np.sqrt(np.mean((average - observed) ** 2)) / np.mean(observed)
        for record in results[-len(selected) :]:
            record.update(
                variogram_relative_rmse=float(error),
                brainsmash_pv=VARIOGRAM_PERCENTILE,
                brainsmash_resample=True,
                spatial_distance="3D Euclidean DKT mid-surface centroids",
            )
        for j, separation in enumerate(bins):
            variograms.append(
                dict(
                    trait=trait,
                    cortical_metric=metric,
                    n_regions=int(mask.sum()),
                    distance_mm=separation,
                    empirical_variogram=observed[j],
                    surrogate_mean=average[j],
                    surrogate_sd=simulated[:, j].std(),
                    relative_rmse=error,
                )
            )
    print("DONE", index, trait, metric, flush=True)
    return results, variograms


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    regions = pd.read_csv(DATA / "dkt62_regions.csv").atlas_label.tolist()
    maps = pd.read_csv(DATA / "normative_maps_dkt62.csv", index_col=0).reindex(regions)
    metadata = pd.read_csv(DATA / "map_metadata.csv").set_index("map")
    distance = np.load(DATA / "dkt62_centroid_euclidean_mm.npy")
    effects = effect_maps(regions)
    spins = spin_indices(regions)
    tasks = [
        (
            i,
            trait,
            metric,
            d.set_index("atlas_label").reindex(regions).beta.to_numpy(),
            distance,
            maps,
            metadata,
            spins,
        )
        for i, ((trait, metric), d) in enumerate(effects.groupby(["trait", "cortical_metric"], sort=False))
    ]
    results, variograms = [], []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for r, v in pool.map(analyze, tasks):
            results.extend(r)
            variograms.extend(v)
    result = pd.DataFrame(results)

    for _, group in result.groupby(["trait", "family"]):
        result.loc[group.index, "q_fdr"] = multipletests(group.p_spatial, method="fdr_bh")[1]
        result.loc[group.index, "q_spin_fdr"] = multipletests(group.p_spin, method="fdr_bh")[1]
        result.loc[group.index, "fdr_family_size"] = len(group)
    result["significant_fdr"] = result.q_fdr < 0.05
    result["significant_spin_fdr"] = result.q_spin_fdr < 0.05
    result["significant_both_fdr"] = result.significant_fdr & result.significant_spin_fdr
    main_result = result[result.trait == "mean_signed_beta_24"]
    supplement = result[result.trait != "mean_signed_beta_24"]
    main_result.to_csv(OUT / "spatial_associations_mean_signed_beta_24.csv", index=False)
    supplement.to_csv(OUT / "spatial_associations_each_skull_trait.csv", index=False)
    pd.DataFrame(variograms).to_csv(OUT / "surrogate_variograms.csv", index=False)
    print("COMPLETE", len(main_result), len(supplement), flush=True)


if __name__ == "__main__":
    main()
