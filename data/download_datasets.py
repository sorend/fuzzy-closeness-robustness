"""Reproducible downloader and preprocessor for all public datasets used in the paper.

Downloads:
  1. 24 diverse real-world networks from SNAP and Netzschleuder (CSV format).
  2. SocioPatterns High School 2013 multi-modal channels (proximity, diaries, survey, facebook).
  3. Copenhagen Networks Study multi-modal channels (bt, calls, sms, fb_friends).
  4. STRING v12.0 Saccharomyces cerevisiae (yeast, taxon 4932) PPI confidence network.
  5. Saccharomyces Genome Database (SGD) phenotype_data.tab for gold-standard essential genes.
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
import requests


DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"

# 24 diverse real-world networks spanning Social, Collaboration, Biological, Technological, Transport, Informational
BENCHMARK_NETWORKS: list[dict[str, str]] = [
    # Social & Communication (7)
    {"id": "email_eu_core", "source": "snap", "url": "https://snap.stanford.edu/data/email-Eu-core.txt.gz", "domain": "Social/Comm"},
    {"id": "facebook_friends", "source": "netz", "net": "facebook_friends", "sub": "facebook_friends", "domain": "Social/Comm"},
    {"id": "facebook_org_s1", "source": "netz", "net": "facebook_organizations", "sub": "S1", "domain": "Social/Comm"},
    {"id": "hamsterster", "source": "netz", "net": "hamsterster", "sub": "full", "domain": "Social/Comm"},
    {"id": "physician_trust", "source": "netz", "net": "physician_trust", "sub": "physician_trust", "domain": "Social/Comm"},
    {"id": "residence_hall", "source": "netz", "net": "residence_hall", "sub": "residence_hall", "domain": "Social/Comm"},
    {"id": "bitcoin_alpha", "source": "netz", "net": "bitcoin_alpha", "sub": "bitcoin_alpha", "domain": "Social/Comm"},
    # Collaboration & Cultural (5)
    {"id": "jazz_collab", "source": "netz", "net": "jazz_collab", "sub": "jazz_collab", "domain": "Collaboration"},
    {"id": "netscience", "source": "netz", "net": "netscience", "sub": "netscience", "domain": "Collaboration"},
    {"id": "new_zealand_collab", "source": "netz", "net": "new_zealand_collab", "sub": "new_zealand_collab", "domain": "Collaboration"},
    {"id": "faculty_hiring_cs", "source": "netz", "net": "faculty_hiring", "sub": "computer_science", "domain": "Collaboration"},
    {"id": "football", "source": "netz", "net": "football", "sub": "football", "domain": "Collaboration"},
    # Biological & Ecological (6)
    {"id": "celegans_neural", "source": "netz", "net": "celegansneural", "sub": "celegansneural", "domain": "Biological"},
    {"id": "celegans_metabolic", "source": "netz", "net": "celegans_metabolic", "sub": "celegans_metabolic", "domain": "Biological"},
    {"id": "interactome_yeast", "source": "netz", "net": "interactome_yeast", "sub": "interactome_yeast", "domain": "Biological"},
    {"id": "collins_yeast", "source": "netz", "net": "collins_yeast", "sub": "collins_yeast", "domain": "Biological"},
    {"id": "foodweb_little_rock", "source": "netz", "net": "foodweb_little_rock", "sub": "foodweb_little_rock", "domain": "Biological"},
    {"id": "diseasome", "source": "netz", "net": "diseasome", "sub": "diseasome", "domain": "Biological"},
    # Technological, Transport & Informational (6)
    {"id": "power_grid", "source": "netz", "net": "power", "sub": "power", "domain": "Tech/Infra"},
    {"id": "euroroad", "source": "netz", "net": "euroroad", "sub": "euroroad", "domain": "Tech/Infra"},
    {"id": "us_airports", "source": "netz", "net": "us_airports", "sub": "top500_2002", "domain": "Tech/Infra"},
    {"id": "london_transport", "source": "netz", "net": "london_transport", "sub": "london_transport", "domain": "Tech/Infra"},
    {"id": "polblogs", "source": "netz", "net": "polblogs", "sub": "polblogs", "domain": "Informational"},
    {"id": "bible_nouns", "source": "netz", "net": "bible_nouns", "sub": "bible_nouns", "domain": "Informational"},
]


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"Downloading {url} -> {dest.name}")
    r = requests.get(url, timeout=120, stream=True)
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 16):
            if chunk:
                f.write(chunk)
    tmp.replace(dest)
    return dest


def _parse_netz_csv_zip(zip_path: Path) -> tuple[list[tuple[str, str]], dict[str, dict[str, str]]]:
    """Parse Netzschleuder CSV zip into (edge_list_of_node_names, node_attrs)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        edges_file = next(n for n in names if n.endswith("edges.csv"))
        nodes_file = next((n for n in names if n.endswith("nodes.csv")), None)

        node_attrs: dict[str, dict[str, str]] = {}
        if nodes_file:
            with zf.open(nodes_file) as f:
                text = io.TextIOWrapper(f, encoding="utf-8", errors="replace")
                reader = csv.reader(text)
                header = next(reader, None)
                if header:
                    header = [h.strip().lstrip("#").strip() for h in header]
                    for row in reader:
                        if not row:
                            continue
                        nid = row[0].strip()
                        node_attrs[nid] = {
                            header[i]: row[i].strip() for i in range(min(len(header), len(row)))
                        }

        edges: list[tuple[str, str]] = []
        with zf.open(edges_file) as f:
            text = io.TextIOWrapper(f, encoding="utf-8", errors="replace")
            reader = csv.reader(text)
            header = next(reader, None)
            for row in reader:
                if len(row) < 2:
                    continue
                u, v = row[0].strip(), row[1].strip()
                if u != v:
                    edges.append((u, v))
    return edges, node_attrs


def _build_lcc_graph(edges: list[tuple[str, str]]) -> ig.Graph:
    """Build simple undirected largest connected component igraph Graph."""
    nodes = sorted({u for e in edges for u in e})
    idx = {u: i for i, u in enumerate(nodes)}
    e_idx = list({(min(idx[u], idx[v]), max(idx[u], idx[v])) for u, v in edges if u != v})
    g = ig.Graph(n=len(nodes), edges=e_idx, directed=False)
    g.vs["orig_id"] = nodes
    g.simplify(multiple=True, loops=True)
    comps = g.connected_components(mode="weak")
    lcc = comps.giant()
    return lcc


def download_benchmark_networks() -> list[dict]:
    """Download all 24 benchmark networks and save LCC edge lists in data/cache/benchmarks/."""
    out_dir = CACHE_DIR / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_rows = []

    for spec in BENCHMARK_NETWORKS:
        nid = spec["id"]
        cache_path = out_dir / f"{nid}.edgelist"
        if not cache_path.exists():
            if spec["source"] == "snap":
                gz_path = _download_file(spec["url"], RAW_DIR / "snap" / f"{nid}.txt.gz")
                edges = []
                with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#"):
                            continue
                        parts = line.split()
                        if len(parts) >= 2 and parts[0] != parts[1]:
                            edges.append((parts[0], parts[1]))
            else:
                url = f"https://networks.skewed.de/net/{spec['net']}/files/{spec['sub']}.csv.zip"
                zip_path = _download_file(url, RAW_DIR / "netz" / f"{nid}.csv.zip")
                edges, _ = _parse_netz_csv_zip(zip_path)

            lcc = _build_lcc_graph(edges)
            with open(cache_path, "w") as f:
                for u, v in lcc.get_edgelist():
                    f.write(f"{u} {v}\n")
        else:
            edges_int = []
            max_v = 0
            with open(cache_path) as f:
                for line in f:
                    u, v = map(int, line.split())
                    edges_int.append((u, v))
                    max_v = max(max_v, u, v)
            lcc = ig.Graph(n=max_v + 1, edges=edges_int, directed=False)

        n = lcc.vcount()
        m = lcc.ecount()
        avg_deg = 2.0 * m / n
        diam = lcc.diameter(directed=False)
        trans = lcc.transitivity_undirected()
        row = {
            "id": nid,
            "domain": spec["domain"],
            "n": n,
            "m": m,
            "avg_deg": round(avg_deg, 2),
            "diameter": int(diam),
            "clustering": round(float(trans), 4),
        }
        meta_rows.append(row)
        print(f"  [{nid:22s}] domain={spec['domain']:13s} n={n:4d} m={m:5d} <k>={avg_deg:5.2f} D={diam:2d} C={trans:.3f}")

    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta_rows, f, indent=2)
    return meta_rows


def download_cross_modal_datasets() -> None:
    """Download SocioPatterns High School 2013 & Copenhagen Networks Study multi-channel networks."""
    cm_dir = CACHE_DIR / "cross_modal"
    cm_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "sp_high_school": ["proximity", "diaries", "survey", "facebook"],
        "copenhagen": ["bt", "calls", "sms", "fb_friends"],
    }

    for net_name, channels in datasets.items():
        net_out = cm_dir / net_name
        net_out.mkdir(parents=True, exist_ok=True)
        for ch in channels:
            url = f"https://networks.skewed.de/net/{net_name}/files/{ch}.csv.zip"
            zip_path = _download_file(url, RAW_DIR / "cross_modal" / f"{net_name}_{ch}.csv.zip")
            edges, node_attrs = _parse_netz_csv_zip(zip_path)
            # Map Netzschleuder internal integer index -> persistent participant ID (name/id attribute if present!)
            id_map = {}
            for k, attrs in node_attrs.items():
                # Prefer 'name' or '_pos' or original label if present
                if "name" in attrs and attrs["name"]:
                    id_map[k] = attrs["name"]
                elif "id" in attrs and attrs["id"]:
                    id_map[k] = attrs["id"]
                else:
                    id_map[k] = k

            # Deduplicate undirected edges using canonical participant IDs
            canon_edges = set()
            for u, v in edges:
                cu = id_map.get(u, u)
                cv = id_map.get(v, v)
                if cu != cv:
                    canon_edges.add((cu, cv) if cu < cv else (cv, cu))

            out_file = net_out / f"{ch}.tsv"
            with open(out_file, "w") as f:
                for u, v in sorted(canon_edges):
                    f.write(f"{u}\t{v}\n")
            nodes = {u for e in canon_edges for u in e}
            print(f"  [cross_modal] {net_name}/{ch}: nodes={len(nodes)}, unique_edges={len(canon_edges)}, node_attr_keys={list(next(iter(node_attrs.values())).keys()) if node_attrs else []}")


def download_string_yeast_and_essentiality() -> None:
    """Download STRING v12.0 yeast PPI network + SGD phenotype_data.tab for essential genes."""
    bio_dir = CACHE_DIR / "string_yeast"
    bio_dir.mkdir(parents=True, exist_ok=True)

    links_gz = _download_file(
        "https://stringdb-downloads.org/download/protein.links.v12.0/4932.protein.links.v12.0.txt.gz",
        RAW_DIR / "string" / "4932.protein.links.v12.0.txt.gz",
    )
    info_gz = _download_file(
        "https://stringdb-downloads.org/download/protein.info.v12.0/4932.protein.info.v12.0.txt.gz",
        RAW_DIR / "string" / "4932.protein.info.v12.0.txt.gz",
    )
    pheno_tab = _download_file(
        "https://downloads.yeastgenome.org/curation/literature/phenotype_data.tab",
        RAW_DIR / "sgd" / "phenotype_data.tab",
    )

    # Parse SGD phenotype_data.tab to identify gold-standard essential ORFs:
    # Columns in SGD phenotype_data.tab:
    # 0: Feature Name (ORF, e.g. YAL001C), 1: Feature Type, 2: Gene Name, 3: SGDID,
    # 4: Reference, 5: Experiment Type, 6: Mutant Type, 7: Allele, 8: Strain,
    # 9: Phenotype (e.g. 'inviable'), ...
    essential_orfs: set[str] = set()
    viable_orfs: set[str] = set()
    with open(pheno_tab, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10:
                continue
            orf = parts[0].strip()
            feat_type = parts[1].strip()
            mutant_type = parts[6].strip().lower()
            phenotype = parts[9].strip().lower()
            if feat_type != "ORF" or "null" not in mutant_type:
                continue
            if phenotype == "inviable":
                essential_orfs.add(orf)
            elif phenotype == "viable":
                viable_orfs.add(orf)

    print(f"  [SGD] Null-mutant inviable (essential) ORFs: {len(essential_orfs)}, viable ORFs: {len(viable_orfs)}")

    # Parse STRING protein info to map 4932.<ORF> -> gene name
    protein_to_orf: dict[str, str] = {}
    with gzip.open(info_gz, "rt", encoding="utf-8") as f:
        header = next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                pid = parts[0].strip()
                orf = pid.split(".", 1)[1] if "." in pid else pid
                protein_to_orf[pid] = orf

    # Filter STRING edges with combined_score >= 400 (medium+ confidence, standard STRING cutoff)
    # and keep undirected unique pairs with score in [400, 1000]
    edge_scores: dict[tuple[str, str], int] = {}
    with gzip.open(links_gz, "rt", encoding="utf-8") as f:
        header = next(f, None)
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            p1, p2, sc = parts[0], parts[1], int(parts[2])
            if sc < 400 or p1 == p2:
                continue
            o1 = protein_to_orf.get(p1, p1.split(".", 1)[-1])
            o2 = protein_to_orf.get(p2, p2.split(".", 1)[-1])
            if o1 == o2:
                continue
            key = (o1, o2) if o1 < o2 else (o2, o1)
            if key not in edge_scores or sc > edge_scores[key]:
                edge_scores[key] = sc

    # Keep only ORFs that have known essentiality status (in essential_orfs or viable_orfs)
    # Actually keep all ORFs in STRING >= 400 LCC, and mark essentiality for each ORF!
    all_nodes = sorted({u for e in edge_scores for u in e})
    idx = {u: i for i, u in enumerate(all_nodes)}
    g = ig.Graph(n=len(all_nodes), edges=[(idx[u], idx[v]) for u, v in edge_scores], directed=False)
    comps = g.connected_components(mode="weak")
    lcc_nodes = set(all_nodes[i] for i in comps[np.argmax(comps.sizes())])

    # Save LCC edges with STRING score and node labels
    kept_nodes = sorted(lcc_nodes)
    k_idx = {u: i for i, u in enumerate(kept_nodes)}
    kept_edges = [(k_idx[u], k_idx[v], sc) for (u, v), sc in edge_scores.items() if u in lcc_nodes and v in lcc_nodes]

    labels = np.array([1 if u in essential_orfs else 0 for u in kept_nodes], dtype=np.int8)
    known = np.array([1 if (u in essential_orfs or u in viable_orfs) else 0 for u in kept_nodes], dtype=np.int8)

    np.savez_compressed(
        bio_dir / "yeast_string_v12.npz",
        nodes=np.array(kept_nodes),
        edges=np.array([(u, v) for u, v, _ in kept_edges], dtype=np.int64),
        scores=np.array([sc for _, _, sc in kept_edges], dtype=np.int32),
        essential=labels,
        known_status=known,
    )
    print(
        f"  [STRING yeast] LCC nodes={len(kept_nodes)}, edges(>=400)={len(kept_edges)}, "
        f"essential={int(labels.sum())} ({100*labels.mean():.1f}%), known_pheno={int(known.sum())}"
    )


if __name__ == "__main__":
    print("=== 1. Downloading 24 benchmark networks ===")
    download_benchmark_networks()
    print("\n=== 2. Downloading cross-modal networks ===")
    download_cross_modal_datasets()
    print("\n=== 3. Downloading STRING yeast + SGD essential genes ===")
    download_string_yeast_and_essentiality()
    print("\nAll datasets downloaded and cached successfully!")
