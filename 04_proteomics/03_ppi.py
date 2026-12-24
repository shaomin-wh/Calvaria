import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

PROJECT = Path(_base)
HERE = PROJECT / "03_results/10_protein_associations/protein_ppi"
REFERENCE = Path(_base + "/inputs/string")
MIN_SCORE, SEED = 700, 20261010
TABLES = HERE / "results"
TABLES.mkdir(parents=True, exist_ok=True)
DATA = REFERENCE
associations = pd.read_csv(HERE.parent / "02_main_tables/protein2920_associations.csv")
associations = associations.loc[associations.significant_bonferroni].rename(
    columns={"feature": "protein", "exposure": "trait"}
)
ANNOTATION = REFERENCE / "9606.protein.info.v12.0.txt.gz"
a = pd.read_csv(ANNOTATION, sep="\t").rename(
    columns={
        "preferred_name": "protein",
        "#string_protein_id": "string_id",
        "annotation": "protein_annotation",
    }
)
a["protein_full_name"] = a.protein_annotation.str.split(";").str[0]
a = (
    a.groupby("protein", sort=False)[["string_id", "protein_full_name", "protein_annotation"]]
    .agg(lambda s: " | ".join(s.dropna().astype(str).drop_duplicates()))
    .reset_index()
)
associations = associations.merge(a, on="protein", how="left")
nodes = (
    associations.groupby("protein")
    .agg(
        string_id=("string_id", "first"),
        n_significant_traits=("trait", "nunique"),
        min_p_bonferroni=("p_bonferroni", "min"),
        protein_full_name=("protein_full_name", "first"),
    )
    .reset_index()
)
symbols = nodes.set_index("string_id").protein.to_dict()
links = pd.read_csv(DATA / "9606.protein.physical.links.v12.0.txt.gz", sep=r"\s+")
links = links.loc[
    links.combined_score.ge(MIN_SCORE) & links.protein1.isin(symbols) & links.protein2.isin(symbols)
].copy()
links["source"] = links.protein1.map(symbols)
links["target"] = links.protein2.map(symbols)
links = links.loc[links.source.ne(links.target)]
links[["source", "target"]] = np.sort(links[["source", "target"]].to_numpy(), axis=1)
edges = (
    links[["source", "target", "combined_score"]]
    .drop_duplicates(["source", "target"])
    .sort_values(["source", "target"])
)
graph = nx.Graph()
graph.add_nodes_from(sorted(nodes.protein))
graph.add_weighted_edges_from((r.source, r.target, r.combined_score / 1000) for r in edges.itertuples())
connected = graph.subgraph([v for v, d in graph.degree if d > 0])
communities = nx.community.louvain_communities(connected, weight="weight", seed=SEED)
communities = sorted(communities, key=lambda s: (-len(s), sorted(s)[0]))
membership = {v: k + 1 for k, group in enumerate(communities) for v in group}
nodes["degree"] = nodes.protein.map(dict(graph.degree))
nodes["weighted_degree"] = nodes.protein.map(dict(graph.degree(weight="weight")))
nodes["module"] = nodes.protein.map(membership).fillna(0).astype(int)
nodes["string_mapped"] = nodes.string_id.notna()
nodes = nodes.sort_values(["degree", "protein"], ascending=[False, True]).reset_index(drop=True)
nodes["rank"] = np.arange(len(nodes)) + 1
nodes.to_csv(TABLES / "ppi_nodes.csv", index=False)
edges.to_csv(TABLES / "ppi_edges.csv", index=False)
nx.write_graphml(graph, TABLES / "ppi_network.graphml")
