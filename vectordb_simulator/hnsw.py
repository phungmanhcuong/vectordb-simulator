"""Hierarchical navigable small world graphs (Malkov and Yashunin, arXiv:1603.09320), in pure Python.

Insert is the paper's algorithm 1 with the neighbour heuristic of algorithm 4 (as hnswlib does it: a candidate is
kept when it is nearer to the new point than to every neighbour kept so far). Layer 0 keeps up to 2*M links, the
other layers M. Levels come from a seeded generator, so a graph built from the same inserts is the same graph.

Deleting marks the node: it stays in the graph as a waypoint and is never returned. A search with a filter walks
every node but only collects the ones the filter accepts, so a selective filter still finds its matches.
"""
from __future__ import annotations

import heapq
import math
import random
from typing import Any, Callable


class HNSW:
    def __init__(self, distance: Callable[[Any, Any], float], *, m: int = 16, ef_construct: int = 100, seed: int = 42):
        if m < 2:
            raise ValueError("m must be at least 2")
        self.distance, self.m, self.m0, self.ef_construct = distance, m, 2 * m, max(ef_construct, m)
        self.ml = 1.0 / math.log(m)
        self.rng = random.Random(seed)
        self.vectors: list = []
        self.keys: list = []
        self.alive: list[bool] = []
        self.links: list[list[list[int]]] = []     # links[node][level] -> neighbour nodes
        self.node_of: dict = {}
        self.entry: int | None = None
        self.top = -1

    def __len__(self) -> int:
        return len(self.node_of)

    # ---- building ------------------------------------------------------------------------------------------------
    def add(self, key, vector) -> None:
        if key in self.node_of:
            self.remove(key)
        node = len(self.vectors)
        level = int(-math.log(1.0 - self.rng.random()) * self.ml)
        self.vectors.append(vector)
        self.keys.append(key)
        self.alive.append(True)
        self.links.append([[] for _ in range(level + 1)])
        self.node_of[key] = node
        if self.entry is None:
            self.entry, self.top = node, level
            return
        ep = self.entry
        for lc in range(self.top, level, -1):
            ep = self._greedy(vector, ep, lc)
        eps = [ep]
        for lc in range(min(level, self.top), -1, -1):
            found = self._search_layer(vector, eps, self.ef_construct, lc)
            chosen = self._select(vector, found, self.m)
            self.links[node][lc] = [n for _, n in chosen]
            limit = self.m0 if lc == 0 else self.m
            for _, n in chosen:
                mine = self.links[n][lc]
                mine.append(node)
                if len(mine) > limit:
                    base = self.vectors[n]
                    ranked = sorted((self.distance(base, self.vectors[x]), x) for x in mine)
                    self.links[n][lc] = [x for _, x in self._select(base, ranked, limit)]
            eps = [n for _, n in found]
        if level > self.top:
            self.entry, self.top = node, level

    def remove(self, key) -> bool:
        node = self.node_of.pop(key, None)
        if node is None:
            return False
        self.alive[node] = False
        return True

    # ---- searching -----------------------------------------------------------------------------------------------
    def search(self, query, k: int, *, ef: int | None = None, accept: Callable[[Any], bool] | None = None) -> list:
        """The keys of up to k nearest live nodes the filter accepts, nearest first."""
        if self.entry is None or k <= 0:
            return []
        ep = self.entry
        for lc in range(self.top, 0, -1):
            ep = self._greedy(query, ep, lc)

        def ok(n):
            return self.alive[n] and (accept is None or accept(self.keys[n]))

        found = self._search_layer(query, [ep], max(ef or k, k), 0, ok)
        return [self.keys[n] for _, n in found[:k]]

    def _greedy(self, q, ep: int, lc: int) -> int:
        best, d_best = ep, self.distance(q, self.vectors[ep])
        changed = True
        while changed:
            changed = False
            for n in self.links[best][lc] if lc < len(self.links[best]) else ():
                d = self.distance(q, self.vectors[n])
                if d < d_best or (d == d_best and n < best):
                    best, d_best, changed = n, d, True
        return best

    def _search_layer(self, q, eps: list[int], ef: int, lc: int, ok: Callable[[int], bool] | None = None) -> list:
        """Algorithm 2. Returns up to ef (distance, node) pairs, nearest first. With `ok`, every node is walked but
        only accepted ones are collected."""
        seen = set(eps)
        candidates = []                 # min-heap of (distance, node)
        results = []                    # max-heap of (-distance, -node): the worst result on top
        for e in eps:
            d = self.distance(q, self.vectors[e])
            heapq.heappush(candidates, (d, e))
            if ok is None or ok(e):
                heapq.heappush(results, (-d, -e))
        while candidates:
            d, c = heapq.heappop(candidates)
            if len(results) >= ef and d > -results[0][0]:
                break
            for n in self.links[c][lc] if lc < len(self.links[c]) else ():
                if n in seen:
                    continue
                seen.add(n)
                dn = self.distance(q, self.vectors[n])
                if len(results) < ef or dn < -results[0][0]:
                    heapq.heappush(candidates, (dn, n))
                    if ok is None or ok(n):
                        heapq.heappush(results, (-dn, -n))
                        if len(results) > ef:
                            heapq.heappop(results)
        return sorted((-d, -n) for d, n in results)

    def _select(self, base, ranked: list, m: int) -> list:
        """Algorithm 4 as in hnswlib: keep a candidate only when it is nearer to the base than to every kept one."""
        if len(ranked) <= m:
            return list(ranked)
        kept: list = []
        for d, n in ranked:
            if len(kept) >= m:
                break
            v = self.vectors[n]
            if all(self.distance(v, self.vectors[x]) >= d for _, x in kept):
                kept.append((d, n))
        return kept
