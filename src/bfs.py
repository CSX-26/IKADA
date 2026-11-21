"""IKADA — Breadth-First Search (Symbolic AI).

Manual BFS using a queue, visited set, and depth limit.
Do NOT replace with networkx.bfs_tree() — manual implementation
required by the exam.

Evidence note: BFS finds activities that share an IP, account, or
service with the flagged one. This is context, not proof of attack.
The decision engine counts only ACT: nodes in the result.
"""
from __future__ import annotations

from collections import defaultdict, deque

import networkx as nx


def bfs(
    graph: nx.Graph,
    start: str,
    max_depth: int = 3,
    verbose: bool = True,
) -> list[tuple[str, int]]:
    """
    BFS from start up to max_depth levels.

    Returns list of (node, depth) in visit order, grouped by level.
    Prints a level-by-level trace when verbose=True.
    """
    visited  = {start}
    queue    = deque([(start, 0)])
    by_depth = defaultdict(list)

    while queue:
        node, depth = queue.popleft()
        by_depth[depth].append(node)

        if depth < max_depth:
            for neighbor in graph.neighbors(node):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))

    if verbose:
        print(f"\n[+] BFS investigation — start: {start}, max_depth: {max_depth}")
        for d in sorted(by_depth):
            nodes_str = ", ".join(by_depth[d][:4])
            if len(by_depth[d]) > 4:
                nodes_str += f" ... (+{len(by_depth[d]) - 4} more)"
            print(f"    depth {d}: {nodes_str}")
        print(f"    visited : {len(visited)} nodes")

        related_acts = [n for n, d in
                        [(n, d) for d in by_depth for n in by_depth[d]]
                        if n.startswith("ACT:") and d > 0]
        print(f"    related activities found : {len(related_acts)}\n")

    return [(n, d) for d in sorted(by_depth) for n in by_depth[d]]


if __name__ == "__main__":
    # Test 1 — linear chain, depth limit
    G1 = nx.Graph()
    G1.add_edges_from([("A","B"), ("B","C"), ("C","D"), ("D","E")])
    print("=== Test 1: linear chain, max_depth=2 (D and E must NOT appear) ===")
    result = bfs(G1, "A", max_depth=2)
    nodes  = [n for n, _ in result]
    assert "D" not in nodes and "E" not in nodes, "FAIL: depth limit not respected"
    print("PASS\n")

    # Test 2 — cycle, no infinite loop
    G2 = nx.Graph()
    G2.add_edges_from([("A","B"), ("B","C"), ("C","A")])
    print("=== Test 2: cycle, max_depth=5 (should visit exactly 3 nodes) ===")
    result = bfs(G2, "A", max_depth=5)
    assert len(result) == 3, f"FAIL: expected 3 nodes, got {len(result)}"
    print("PASS\n")

    # Test 3 — single node, no neighbors
    G3 = nx.Graph()
    G3.add_node("A")
    print("=== Test 3: single node ===")
    result = bfs(G3, "A", max_depth=3)
    assert result == [("A", 0)], "FAIL: single node should return [(A, 0)]"
    print("PASS\n")