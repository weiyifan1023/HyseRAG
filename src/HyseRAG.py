"""HyseRAG: hyperbolic hierarchy construction and dual-space retrieval."""

import logging
import math

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from torch.nn import functional as F
from tqdm import tqdm

from .dsi import DSI
from .embedding_store import EmbeddingStore

logger = logging.getLogger(__name__)


def semantic_graph(embeddings, knn, device):
    """Symmetrize cosine kNN edges and normalize with D^(-1/2) A D^(-1/2)."""
    n = len(embeddings)
    if n < 2:
        raise ValueError("At least two chunks are required")
    vectors = normalize(embeddings)
    model = NearestNeighbors(n_neighbors=min(knn + 1, n), metric="cosine")
    distances, indices = model.fit(vectors).kneighbors(vectors)
    edges = {}
    for i, (neighbors, row) in enumerate(zip(indices, distances)):
        for j, distance in zip(neighbors[1:], row[1:]):
            key = tuple(sorted((i, int(j))))
            edges[key] = max(edges.get(key, -math.inf), 1.0 - distance)
    pairs = torch.tensor(list(edges), dtype=torch.long, device=device).T
    weights = torch.tensor(list(edges.values()), dtype=torch.float32, device=device)
    adj = torch.sparse_coo_tensor(
        torch.cat((pairs, pairs.flip(0)), dim=1), weights.repeat(2), (n, n)
    ).coalesce()
    degree = adj.sum(dim=1).to_dense()
    if (degree < 0).any():
        raise ValueError("Negative weighted degree; check the corpus and embedding model")
    factor = degree.pow(-0.5)
    factor.masked_fill_(torch.isinf(factor), 0)
    return factor[:, None] * adj * factor[None, :]


def min_max_normalize(values):
    lo, hi = values.min(), values.max()
    return np.ones_like(values) if lo == hi else (values - lo) / (hi - lo)


class HyseRAG:
    def __init__(self, config, encoder, ner, device, cache_dir):
        self.config = config
        self.device = device
        self.ner = ner
        self.store = EmbeddingStore(encoder, cache_dir, config)

    def index(self, passages):
        cfg = self.config
        self.passages = passages
        logger.info("Loading or encoding %d chunks", len(passages))
        self.embeddings = self.store.cached("chunks", passages)
        logger.info("Loading or extracting named entities")
        self.entities = self.ner.vocabulary(passages, self.store.directory, cfg.spacy_model)
        if self.entities:
            logger.info("Loading or encoding %d entities", len(self.entities))
            self.entity_embeddings = self.store.cached("entities", self.entities)
        self.x = torch.as_tensor(self.embeddings, dtype=torch.float32, device=self.device)
        self.adj = semantic_graph(self.embeddings, cfg.knn, self.device)
        self.model = DSI(self.x.shape[1], cfg).to(self.device)
        logger.info("Training the hyperbolic index, widths=%s", cfg.preset.widths)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.model.train()
        for epoch in range(cfg.epochs):
            optimizer.zero_grad()
            loss = self.model.se_loss(self.x, self.adj)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite structural entropy at epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            if epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == cfg.epochs:
                logger.info("Epoch %d/%d: DSI %.6f", epoch + 1, cfg.epochs, loss.item())
        self.model.eval()
        self._extract_index()

    @torch.no_grad()
    def _extract_index(self):
        # The virtual graph is used for training only.
        _, self.assignments, _ = self.model.encoder(self.x, self.adj)
        anchor = self.assignments[self.model.encoder.height]
        self.prototypes = F.normalize(anchor.T @ self.x, dim=1).cpu().numpy()
        self.members = [np.flatnonzero(column > self.config.membership_threshold)
                        for column in anchor.cpu().numpy().T]
        active = sum(bool(len(ids)) for ids in self.members)
        if not active:
            raise RuntimeError("No active communities at the membership threshold")
        logger.info("Hierarchy %s: %d active leaf-adjacent communities",
                    self.config.preset.widths, active)

    @torch.no_grad()
    def _hyperbolic_scores(self, query):
        # Insert one query into the fixed semantic graph without mutating the index.
        similarities = self.embeddings @ query
        sharp = np.exp(-(1.0 - similarities) / 0.3)
        top = np.argsort(similarities)[::-1][:self.config.knn]
        valid = top[sharp[top] >= 0.1]
        ids = torch.as_tensor(valid, device=self.device)
        weights = torch.as_tensor(sharp[valid], dtype=self.x.dtype, device=self.device)
        n = len(self.x)
        q = torch.as_tensor(query, dtype=self.x.dtype, device=self.device)
        x = torch.cat([self.x, q[None, :]], dim=0)
        adj = self.adj.coalesce()
        target = torch.full_like(ids, n)
        edges = torch.stack([torch.cat([ids, target]), torch.cat([target, ids])])
        indices = torch.cat([adj.indices(), edges], dim=1)
        values = torch.cat([adj.values(), weights, weights])
        sums = values.new_zeros(n + 1).scatter_add_(0, indices[0], values)
        values = values / sums.masked_fill(sums == 0, 1.0)[indices[0]]
        augmented = torch.sparse_coo_tensor(indices, values, (n + 1, n + 1)).coalesce()
        # The two graph convolutions produce the same leaf coordinates as a
        # full forward pass. The upper levels are not used for query distances.
        nodes = self.model.encoder.embed_leaf(x, augmented)
        distances = self.model.manifold.dist(nodes[-1:], nodes[:-1])
        return 1.0 / (1.0 + distances.cpu().numpy())

    def _seed_entities(self, names):
        names = sorted({name.lower() for name in names})
        if not names or not self.entities:
            return {}
        similarities = self.entity_embeddings @ self.store.encode(names).T
        seeds = {}
        for column in similarities.T:
            best = int(column.argmax())
            if column[best] >= self.config.entity_sim_threshold:
                seeds.setdefault(best, float(column[best]))
        return seeds

    def _coarse_grained_matching(self, query):
        scores = self.prototypes @ query
        candidates = {}
        for j in np.argsort(scores)[::-1]:
            # Membership controls eligibility, not the magnitude of the prior.
            for i in self.members[j]:
                candidates[i] = max(candidates.get(i, 0.0), float(scores[j]))
        return candidates

    def _fine_grained_matching(self, query, candidates, hyp_scores, seeds):
        cfg = self.config
        ids = list(candidates)
        dense = self.embeddings[ids] @ query
        hyp = hyp_scores[ids]
        if len(ids) > 1:
            dense = min_max_normalize(dense)
            hyp = min_max_normalize(hyp)
        scores = {}
        for pos, i in enumerate(ids):
            text = self.passages[i].lower()
            bonus = 0.0
            for entity, weight in seeds.items():
                name = self.entities[entity].lower()
                if name and name in text:
                    bonus += weight * math.log(1 + text.count(name))
            fine = cfg.w_euclidean * dense[pos] + cfg.w_hyperbolic * hyp[pos] + math.log(1 + bonus)
            scores[int(i)] = float(cfg.gamma_coarse * candidates[i] + cfg.gamma_fine * fine)
        ranked = sorted(scores, key=scores.get, reverse=True)[:cfg.retrieval_top_k]
        return ranked, [scores[i] for i in ranked]

    def retrieve(self, questions):
        queries = self.store.encode([q["pseudo_content"] for q in questions])
        entities = self.ner.extract([q["question"] for q in questions])
        results = []
        for question, query, names in tqdm(zip(questions, queries, entities, strict=True),
                                           total=len(questions), desc="Retrieval"):
            candidates = self._coarse_grained_matching(query)
            ranked, scores = self._fine_grained_matching(
                query, candidates, self._hyperbolic_scores(query), self._seed_entities(names)
            )
            results.append({
                "id": question["id"], "question": question["question"],
                "gold_answer": question["answer"], "chunk_ids": ranked,
                "sorted_passage": [self.passages[i] for i in ranked],
                "sorted_passage_scores": scores,
            })
        return results
