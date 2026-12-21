"""A lightweight GraphRAG that runs fully on CPU.

1. Extract entities from each chunk (organisations, people, places, money, percentages, dates).
2. Build an entity graph: an edge links two entities that appear in the same chunk.
3. Detect communities in the graph to summarise themes for "big picture" questions.
4. Answer a question by fusing two rankings with Reciprocal Rank Fusion (RRF):
   lexical TF-IDF search, and graph search that expands the question's entities to their
   neighbours. Graph search finds chunks that share no words with the question but are
   connected to its entities.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunking import Chunk

_ORG_SUFFIX = r"(?:Bank|Ltd\.?|Limited|Inc\.?|Corp\.?|Corporation|Group|Fund|Authority|Ministry|Board|Exchange)"
_PATTERNS = {
    "ORG": re.compile(rf"\b(?:[A-Z][\w&.-]*\s+){{0,4}}{_ORG_SUFFIX}\b"),
    "ACRONYM": re.compile(r"\b[A-Z]{2,6}\b"),
    "MONEY": re.compile(r"(?:₹|Rs\.?|INR|USD|\$)\s?\d[\d,]*(?:\.\d+)?\s?(?:crore|lakh|million|billion|bn|mn)?", re.I),
    "PERCENT": re.compile(r"\b\d+(?:\.\d+)?\s?%"),
    "DATE": re.compile(r"\b(?:Q[1-4]\s?FY\d{2,4}|FY\s?\d{2,4}|(?:19|20)\d{2})\b"),
    "NAME": re.compile(r"\b(?:[A-Z][a-z]+\s){1,3}[A-Z][a-z]+\b"),
}
_STOP_ENTITIES = {"The", "This", "That", "These", "In", "On", "For", "And", "Of", "A", "An"}


def extract_entities(text: str) -> set[str]:
    """Rule-based extraction so the pipeline works offline; an LLM extractor can replace it."""
    found: set[str] = set()
    for label, pattern in _PATTERNS.items():
        for match in pattern.findall(text):
            value = " ".join(match.split()).strip(" .,")
            if not value or value in _STOP_ENTITIES:
                continue
            if label == "NAME" and value.split()[0] in _STOP_ENTITIES:
                value = " ".join(value.split()[1:])
            if len(value) >= 2:
                found.add(value)
    return found


@dataclass
class GraphIndex:
    chunks: list[Chunk]
    graph: nx.Graph = field(default_factory=nx.Graph)
    entity_chunks: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    communities: list[set[str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._by_id = {c.id: c for c in self.chunks}
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform([c.text for c in self.chunks]) if self.chunks else None

    @classmethod
    def build(cls, chunks: list[Chunk]) -> "GraphIndex":
        index = cls(chunks)
        for chunk in chunks:
            entities = sorted(extract_entities(chunk.text))
            for entity in entities:
                index.graph.add_node(entity)
                index.entity_chunks[entity].add(chunk.id)
            for i, a in enumerate(entities):
                for b in entities[i + 1:]:
                    weight = index.graph.get_edge_data(a, b, {}).get("weight", 0)
                    index.graph.add_edge(a, b, weight=weight + 1)
        if index.graph.number_of_edges():
            index.communities = [set(c) for c in greedy_modularity_communities(index.graph, weight="weight")]
        return index

    # ---------- retrieval ----------

    def lexical_search(self, query: str, k: int = 5) -> list[str]:
        if self._matrix is None:
            return []
        scores = cosine_similarity(self._vectorizer.transform([query]), self._matrix)[0]
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i].id for i in ranked[:k] if scores[i] > 0]

    def query_entities(self, query: str) -> set[str]:
        q = query.lower()
        return {e for e in self.graph.nodes if len(e) > 2 and e.lower() in q} | (
            extract_entities(query) & set(self.graph.nodes))

    def graph_search(self, query: str, k: int = 5, hops: int = 1) -> list[str]:
        seeds = self.query_entities(query)
        if not seeds:
            return []
        weights: Counter[str] = Counter()
        for seed in seeds:
            weights[seed] += 2.0  # direct mention counts more than a neighbour
            frontier = {seed}
            for _ in range(hops):
                nxt = set()
                for node in frontier:
                    for nb, data in self.graph[node].items():
                        weights[nb] += data.get("weight", 1) / (1 + self.graph.degree(nb))
                        nxt.add(nb)
                frontier = nxt
        chunk_scores: Counter[str] = Counter()
        for entity, w in weights.items():
            for chunk_id in self.entity_chunks.get(entity, ()):
                chunk_scores[chunk_id] += w
        return [cid for cid, _ in chunk_scores.most_common(k)]

    def search(self, query: str, k: int = 5, rrf_k: int = 60) -> list[Chunk]:
        """Hybrid retrieval: fuse lexical and graph rankings with Reciprocal Rank Fusion."""
        fused: Counter[str] = Counter()
        for ranking in (self.lexical_search(query, k * 2), self.graph_search(query, k * 2)):
            for rank, cid in enumerate(ranking):
                fused[cid] += 1.0 / (rrf_k + rank + 1)
        return [self._by_id[cid] for cid, _ in fused.most_common(k)]

    def community_summaries(self, top_n: int = 5) -> list[list[str]]:
        """Most connected entities per community: a cheap 'global' view of the corpus."""
        summaries = []
        for community in sorted(self.communities, key=len, reverse=True):
            ranked = sorted(community, key=lambda e: self.graph.degree(e, weight="weight"), reverse=True)
            summaries.append(ranked[:top_n])
        return summaries
