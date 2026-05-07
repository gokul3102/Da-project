"""
Graph Analysis Module
Computes PageRank, Degree, Betweenness, and Closeness Centrality
using NetworkX on a CSV edge-list dataset.
"""

import pandas as pd
import networkx as nx
import numpy as np
import json
import os


class GraphAnalyzer:
    """
    Loads a CSV edge-list (source, target) and runs all
    influence-analysis algorithms.
    """

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.G = None
        self._load_graph()

    # ── Data Loading ──────────────────────────────────────────────────────────

    def _load_graph(self):
        """Read CSV and build a directed NetworkX graph."""
        df = pd.read_csv(self.csv_path)

        # Normalise column names (strip whitespace, lowercase)
        df.columns = [c.strip().lower() for c in df.columns]

        if "source" not in df.columns or "target" not in df.columns:
            raise ValueError("CSV must contain 'source' and 'target' columns.")

        # Drop self-loops and nulls
        df = df.dropna(subset=["source", "target"])
        df = df[df["source"] != df["target"]]

        # Convert to string so node IDs are consistent
        df["source"] = df["source"].astype(str)
        df["target"] = df["target"].astype(str)

        self.G = nx.DiGraph()
        for _, row in df.iterrows():
            self.G.add_edge(row["source"], row["target"])

    # ── Centrality Algorithms ─────────────────────────────────────────────────

    def compute_pagerank(self, alpha: float = 0.85) -> dict:
        """Google PageRank (damping factor α)."""
        return nx.pagerank(self.G, alpha=alpha)

    def compute_degree_centrality(self) -> dict:
        """In-degree centrality (normalised)."""
        return nx.in_degree_centrality(self.G)

    def compute_betweenness_centrality(self) -> dict:
        """Betweenness centrality (normalised)."""
        return nx.betweenness_centrality(self.G, normalized=True)

    def compute_closeness_centrality(self) -> dict:
        """Closeness centrality."""
        return nx.closeness_centrality(self.G)

    # ── Composite Score ───────────────────────────────────────────────────────

    def compute_composite_score(
        self,
        pagerank: dict,
        degree: dict,
        betweenness: dict,
        closeness: dict,
        weights=(0.4, 0.2, 0.2, 0.2),
    ) -> dict:
        """
        Weighted composite influence score combining all four metrics.
        Weights: (pagerank, degree, betweenness, closeness)
        """
        nodes = list(self.G.nodes())
        scores = {}
        for node in nodes:
            scores[node] = (
                weights[0] * pagerank.get(node, 0)
                + weights[1] * degree.get(node, 0)
                + weights[2] * betweenness.get(node, 0)
                + weights[3] * closeness.get(node, 0)
            )
        return scores

    # ── Full Analysis ─────────────────────────────────────────────────────────

    def run_full_analysis(self) -> dict:
        """
        Run all algorithms and return a structured results dict
        ready for Jinja2 templates.
        """
        pagerank     = self.compute_pagerank()
        degree       = self.compute_degree_centrality()
        betweenness  = self.compute_betweenness_centrality()
        closeness    = self.compute_closeness_centrality()
        composite    = self.compute_composite_score(pagerank, degree, betweenness, closeness)

        # Sort by composite score descending
        ranked = sorted(composite.items(), key=lambda x: x[1], reverse=True)

        top10 = ranked[:10]
        most_influential = top10[0] if top10 else ("N/A", 0)

        # Build per-node detail list for top 10
        top10_details = []
        for rank, (node, score) in enumerate(top10, start=1):
            top10_details.append({
                "rank":        rank,
                "node":        node,
                "composite":   round(score, 6),
                "pagerank":    round(pagerank.get(node, 0), 6),
                "degree":      round(degree.get(node, 0), 6),
                "betweenness": round(betweenness.get(node, 0), 6),
                "closeness":   round(closeness.get(node, 0), 6),
                "connections": self.G.in_degree(node) + self.G.out_degree(node),
            })

        # Chart data (top 15 for bar charts)
        top15 = ranked[:15]
        chart_labels  = [n for n, _ in top15]
        chart_scores  = [round(s, 6) for _, s in top15]
        chart_pr      = [round(pagerank.get(n, 0), 6) for n, _ in top15]
        chart_deg     = [round(degree.get(n, 0), 6) for n, _ in top15]
        chart_bet     = [round(betweenness.get(n, 0), 6) for n, _ in top15]
        chart_clo     = [round(closeness.get(n, 0), 6) for n, _ in top15]

        # Graph-level stats
        num_nodes       = self.G.number_of_nodes()
        num_edges       = self.G.number_of_edges()
        avg_degree      = round(sum(dict(self.G.degree()).values()) / max(num_nodes, 1), 2)
        density         = round(nx.density(self.G), 6)
        is_connected    = nx.is_weakly_connected(self.G)
        num_components  = nx.number_weakly_connected_components(self.G)

        return {
            "num_nodes":         num_nodes,
            "num_edges":         num_edges,
            "avg_degree":        avg_degree,
            "density":           density,
            "is_connected":      is_connected,
            "num_components":    num_components,
            "most_influential":  most_influential[0],
            "top_score":         round(most_influential[1], 6),
            "top10":             top10_details,
            "chart_labels":      json.dumps(chart_labels),
            "chart_scores":      json.dumps(chart_scores),
            "chart_pagerank":    json.dumps(chart_pr),
            "chart_degree":      json.dumps(chart_deg),
            "chart_betweenness": json.dumps(chart_bet),
            "chart_closeness":   json.dumps(chart_clo),
        }

    # ── Graph JSON for D3 / Vis.js ────────────────────────────────────────────

    def get_graph_json(self) -> dict:
        """
        Return nodes + links in a format suitable for
        D3.js / Vis.js force-directed graph.
        Limits to 200 nodes for browser performance.
        """
        pagerank = self.compute_pagerank()
        composite = self.compute_composite_score(
            pagerank,
            self.compute_degree_centrality(),
            self.compute_betweenness_centrality(),
            self.compute_closeness_centrality(),
        )

        # Pick top-200 nodes by composite score
        top_nodes = set(
            n for n, _ in sorted(composite.items(), key=lambda x: x[1], reverse=True)[:200]
        )

        nodes = []
        for node in top_nodes:
            score = composite.get(node, 0)
            nodes.append({
                "id":    node,
                "label": str(node),
                "value": round(score * 1000, 4),   # size hint
                "score": round(score, 6),
                "pagerank": round(pagerank.get(node, 0), 6),
            })

        links = []
        for src, tgt in self.G.edges():
            if src in top_nodes and tgt in top_nodes:
                links.append({"source": src, "target": tgt})

        return {"nodes": nodes, "links": links}

    # ── Search ────────────────────────────────────────────────────────────────

    def search_node(self, query: str) -> list:
        """Return nodes whose ID contains the query string."""
        pagerank   = self.compute_pagerank()
        composite  = self.compute_composite_score(
            pagerank,
            self.compute_degree_centrality(),
            self.compute_betweenness_centrality(),
            self.compute_closeness_centrality(),
        )

        results = []
        for node in self.G.nodes():
            if query in str(node).lower():
                results.append({
                    "node":      str(node),
                    "score":     round(composite.get(node, 0), 6),
                    "pagerank":  round(pagerank.get(node, 0), 6),
                    "in_degree": self.G.in_degree(node),
                    "out_degree": self.G.out_degree(node),
                })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:20]
