"""Audit of the preprocessing actually applied by ``data/download_datasets.py``.

Re-parses the raw downloads in ``data/raw/`` and reports, for every dataset,
what the cached graphs used by the experiments discard or transform:

* benchmarks: source directedness (Netzschleuder/SNAP metadata), self-loops,
  multi-edges / reciprocal arcs collapsed by symmetrization, discarded edge
  attributes (weights, signs, layers, timestamps), isolated nodes listed in the
  source but absent from the edge list, and the share of nodes/edges retained in
  the largest connected component (LCC). It also checks that the cached
  ``data/cache/benchmarks/*.edgelist`` files and ``metadata.json`` are exactly
  reproduced by the documented pipeline.
* cross-modal channels: participants listed by the source vs. participants with
  at least one tie, symmetrized tie counts, and for each evaluated channel pair
  the shared-participant count and the connectivity of the induced graphs.
* STRING: protein, edge and LCC counts and the phenotype-labelled subset.

Writes CSVs to ``results/preprocessing/``. Requires only the raw files (no network access).

Usage:
    uv run python data/preprocessing_audit.py
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path
import zipfile

import igraph as ig
import numpy as np
import pandas as pd

from download_datasets import BENCHMARK_NETWORKS, CACHE_DIR, RAW_DIR, _build_lcc_graph, _parse_netz_csv_zip

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "preprocessing"

# Directedness / bipartiteness as declared by the source repository
# (Netzschleuder API https://networks.skewed.de/api/net/<name>, SNAP dataset page),
# retrieved 2026-12-02.
SOURCE_PROPERTIES: dict[str, dict[str, object]] = {
    "email_eu_core": {"directed": True, "bipartite": False},
    "facebook_friends": {"directed": False, "bipartite": False},
    "facebook_org_s1": {"directed": False, "bipartite": False},
    "hamsterster": {"directed": False, "bipartite": False},
    "physician_trust": {"directed": True, "bipartite": False},
    "residence_hall": {"directed": True, "bipartite": False},
    "bitcoin_alpha": {"directed": True, "bipartite": False},
    "jazz_collab": {"directed": False, "bipartite": False},
    "netscience": {"directed": False, "bipartite": False},
    "new_zealand_collab": {"directed": False, "bipartite": False},
    "faculty_hiring_cs": {"directed": True, "bipartite": False},
    "football": {"directed": False, "bipartite": False},
    "celegans_neural": {"directed": True, "bipartite": False},
    "celegans_metabolic": {"directed": False, "bipartite": False},
    "interactome_yeast": {"directed": False, "bipartite": False},
    "collins_yeast": {"directed": False, "bipartite": False},
    "foodweb_little_rock": {"directed": True, "bipartite": False},
    "diseasome": {"directed": False, "bipartite": True},
    "power_grid": {"directed": False, "bipartite": False},
    "euroroad": {"directed": False, "bipartite": False},
    "us_airports": {"directed": False, "bipartite": False},
    "london_transport": {"directed": False, "bipartite": False},
    "polblogs": {"directed": True, "bipartite": False},
    "bible_nouns": {"directed": False, "bipartite": False},
}

CROSS_MODAL_DIRECTED = {
    ("sp_high_school", "proximity"): False,
    ("sp_high_school", "diaries"): True,
    ("sp_high_school", "survey"): True,
    ("sp_high_school", "facebook"): False,
    ("copenhagen", "bt"): False,
    ("copenhagen", "calls"): True,
    ("copenhagen", "sms"): True,
    ("copenhagen", "fb_friends"): False,
}

CROSS_MODAL_PAIRS = {
    "sp_high_school": [
        ("proximity", "diaries"),
        ("proximity", "survey"),
        ("proximity", "facebook"),
        ("diaries", "survey"),
        ("survey", "facebook"),
    ],
    "copenhagen": [
        ("bt", "fb_friends"),
        ("bt", "sms"),
        ("bt", "calls"),
        ("calls", "sms"),
        ("sms", "fb_friends"),
        ("calls", "fb_friends"),
    ],
}


def _raw_rows_netz(zip_path: Path) -> tuple[list[tuple[str, str]], list[str], int]:
    """Return (all edge rows incl. self-loops, discarded edge columns, #nodes listed in nodes.csv)."""
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        e_name = next(n for n in names if n.endswith("edges.csv"))
        n_name = next((n for n in names if n.endswith("nodes.csv")), None)
        with zf.open(e_name) as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
            header = [h.strip().lstrip("#").strip() for h in next(reader)]
            rows = [(r[0].strip(), r[1].strip()) for r in reader if len(r) >= 2]
        n_listed = 0
        if n_name:
            with zf.open(n_name) as f:
                n_listed = sum(1 for line in f) - 1
    return rows, header[2:], n_listed


def _raw_rows_snap(gz_path: Path) -> list[tuple[str, str]]:
    rows = []
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 2:
                    rows.append((parts[0], parts[1]))
    return rows


def _load_cached_edgelist(path: Path) -> list[tuple[int, int]]:
    with open(path) as f:
        return [tuple(map(int, line.split())) for line in f]  # type: ignore[misc]


def audit_benchmarks() -> pd.DataFrame:
    meta = {m["id"]: m for m in json.load(open(CACHE_DIR / "benchmarks" / "metadata.json"))}
    out = []
    for spec in BENCHMARK_NETWORKS:
        nid = spec["id"]
        if spec["source"] == "snap":
            rows = _raw_rows_snap(RAW_DIR / "snap" / f"{nid}.txt.gz")
            dropped_cols: list[str] = []
            n_listed = 0
        else:
            rows, dropped_cols, n_listed = _raw_rows_netz(RAW_DIR / "netz" / f"{nid}.csv.zip")
        loops = sum(1 for u, v in rows if u == v)
        nonloop = [(u, v) for u, v in rows if u != v]
        ordered = set(nonloop)
        unordered = {(u, v) if u < v else (v, u) for u, v in nonloop}
        reciprocated = sum(1 for u, v in ordered if (v, u) in ordered)
        nodes_in_edges = {x for e in nonloop for x in e}

        lcc = _build_lcc_graph(nonloop)
        cached = _load_cached_edgelist(CACHE_DIR / "benchmarks" / f"{nid}.edgelist")
        cache_match = sorted(map(tuple, map(sorted, lcc.get_edgelist()))) == sorted(map(tuple, map(sorted, cached)))
        m_meta = meta[nid]
        props = SOURCE_PROPERTIES[nid]
        out.append({
            "id": nid,
            "source": "SNAP" if spec["source"] == "snap" else "Netzschleuder",
            "source_record": spec.get("url") or f"{spec['net']}/{spec['sub']}",
            "source_directed": props["directed"],
            "source_bipartite": props["bipartite"],
            "raw_edge_rows": len(rows),
            "self_loops_removed": loops,
            "ordered_nonloop_pairs": len(ordered),
            "duplicate_rows_collapsed": len(nonloop) - len(ordered),
            "reciprocated_arc_share": round(reciprocated / len(ordered), 4) if ordered else 0.0,
            "undirected_pairs": len(unordered),
            "nodes_listed": n_listed,
            "nodes_with_edges": len(nodes_in_edges),
            "isolated_listed_nodes_dropped": max(0, n_listed - len(nodes_in_edges)),
            "lcc_n": lcc.vcount(),
            "lcc_m": lcc.ecount(),
            "lcc_node_share": round(lcc.vcount() / len(nodes_in_edges), 4),
            "lcc_edge_share": round(lcc.ecount() / len(unordered), 4),
            "discarded_edge_attributes": ";".join(c for c in dropped_cols if not c.startswith("_")) or "-",
            "cache_reproduced": bool(cache_match),
            "metadata_n_m_match": (m_meta["n"], m_meta["m"]) == (lcc.vcount(), lcc.ecount()),
        })
    return pd.DataFrame(out)


def _tsv_edges(path: Path) -> list[tuple[str, str]]:
    with open(path) as f:
        return [tuple(line.rstrip("\n").split("\t")) for line in f if line.strip()]  # type: ignore[misc]


def _induced(edges: list[tuple[str, str]], nodes: list[str]) -> ig.Graph:
    idx = {u: i for i, u in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=[(idx[u], idx[v]) for u, v in edges if u in idx and v in idx], directed=False)
    g.simplify()
    return g


def audit_cross_modal() -> tuple[pd.DataFrame, pd.DataFrame]:
    ch_rows, pair_rows = [], []
    for ds, pairs in CROSS_MODAL_PAIRS.items():
        channels = sorted({c for p in pairs for c in p})
        edges = {}
        for ch in channels:
            raw_rows, dropped_cols, n_listed = _raw_rows_netz(RAW_DIR / "cross_modal" / f"{ds}_{ch}.csv.zip")
            edges[ch] = _tsv_edges(CACHE_DIR / "cross_modal" / ds / f"{ch}.tsv")
            nodes = sorted({x for e in edges[ch] for x in e})
            g = _induced(edges[ch], nodes)
            ch_rows.append({
                "dataset": ds,
                "channel": ch,
                "source_directed": CROSS_MODAL_DIRECTED[(ds, ch)],
                "raw_edge_rows": len(raw_rows),
                "discarded_edge_attributes": ";".join(c for c in dropped_cols if not c.startswith("_")) or "-",
                "participants_listed": n_listed,
                "participants_with_ties": len(nodes),
                "undirected_ties": g.ecount(),
                "components": len(g.connected_components()),
                "lcc_n": g.connected_components().giant().vcount(),
            })
        for a, b in pairs:
            na = {x for e in edges[a] for x in e}
            nb = {x for e in edges[b] for x in e}
            shared = sorted(na & nb)
            row = {"dataset": ds, "pair": f"{a}_vs_{b}", "n_a": len(na), "n_b": len(nb), "n_shared": len(shared)}
            for tag, ch in (("a", a), ("b", b)):
                full = _induced(edges[ch], sorted(na if tag == "a" else nb))
                sub = _induced(edges[ch], shared)
                row[f"full_{tag}_components"] = len(full.connected_components())
                row[f"induced_{tag}_isolated"] = int(sum(1 for d in sub.degree() if d == 0))
                row[f"induced_{tag}_components"] = len(sub.connected_components())
                row[f"induced_{tag}_lcc_n"] = sub.connected_components().giant().vcount()
            pair_rows.append(row)
    return pd.DataFrame(ch_rows), pd.DataFrame(pair_rows)


def audit_string() -> pd.DataFrame:
    d = np.load(CACHE_DIR / "string_yeast" / "yeast_string_v12.npz", allow_pickle=True)
    n = int(d["essential"].size)
    scores = d["scores"]
    g = ig.Graph(n=n, edges=d["edges"].tolist(), directed=False)
    rows = []
    for cutoff in (400, 700, 900):
        keep = scores >= cutoff
        gc = ig.Graph(n=n, edges=d["edges"][keep].tolist(), directed=False)
        rows.append({
            "graph": f"STRING>= {cutoff}",
            "n_nodes": n,
            "m_edges": int(keep.sum()),
            "isolated_nodes": int(sum(1 for x in gc.degree() if x == 0)),
            "lcc_n": gc.connected_components().giant().vcount(),
            "known_phenotype": int(d["known_status"].sum()),
            "essential": int(d["essential"][d["known_status"].astype(bool)].sum()),
        })
    assert g.is_connected()
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bench = audit_benchmarks()
    bench.to_csv(OUT_DIR / "benchmark_preprocessing.csv", index=False)
    ch, pairs = audit_cross_modal()
    ch.to_csv(OUT_DIR / "cross_modal_channels.csv", index=False)
    pairs.to_csv(OUT_DIR / "cross_modal_pairs.csv", index=False)
    st = audit_string()
    st.to_csv(OUT_DIR / "string_preprocessing.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(bench.to_string(index=False))
        print(ch.to_string(index=False))
        print(pairs.to_string(index=False))
        print(st.to_string(index=False))


if __name__ == "__main__":
    main()
