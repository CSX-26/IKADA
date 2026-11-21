"""IKADA — Graph Builder.

Constructs a global undirected graph connecting activities, events,
IPs, accounts, and services.

Each activity has two kinds of edges:
  - ACT → EVT  : the raw events that belong to it
  - ACT → IP / ACC / SVC  : direct "fingerprint" edges (shortcut)

The direct fingerprint edges are what make cross-activity discovery
work at depth 2:
  ACT:A0201 (d=0) → IP:192.168.1.14 (d=1) → ACT:A0042 (d=2)
Without them, the other activity's ACT node sits at depth 4
and BFS never reaches it at max_depth=3.

DC node intentionally excluded — it connects every event and
would make the entire dataset reachable from any start node.
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd

DATA     = Path(__file__).resolve().parent.parent / "data"
RAW_FILE = DATA / "events.csv"


def build_graph(df: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()

    for idx, row in df.iterrows():
        act_id = f"ACT:{row['activity_id']}"
        evt_id = f"EVT:{idx}"
        ip_id  = f"IP:{row['source_ip']}"
        acc_id = f"ACC:{row['username']}"

        # Raw event chain
        G.add_edge(act_id, evt_id)
        G.add_edge(evt_id, ip_id)
        G.add_edge(evt_id, acc_id)

        # Direct fingerprint edges — shortens cross-activity path to 2 hops
        G.add_edge(act_id, ip_id)
        G.add_edge(act_id, acc_id)

        if pd.notna(row["target_service"]) and str(row["target_service"]).strip():
            svc_id = f"SVC:{row['target_service']}"
            G.add_edge(evt_id, svc_id)
            G.add_edge(act_id, svc_id)

    return G


if __name__ == "__main__":
    print("[+] Building global graph from events.csv ...")
    df = pd.read_csv(RAW_FILE)
    G  = build_graph(df)
    print(f"[+] Graph built: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges.")

    from bfs import bfs

    sample_act = "ACT:A0201"
    result     = bfs(G, sample_act, max_depth=3)

    related_acts = [n for n, d in result if n.startswith("ACT:") and d > 0]
    print(f"[+] Related activities found at depth ≤ 3 : {len(related_acts)}")
    print(f"[+] Sample : {related_acts[:5]}")