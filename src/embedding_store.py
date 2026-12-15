"""Content-addressed caches for the two MPNet embedding matrices and corpus NER."""

import hashlib
import json
import os
import tempfile

import numpy as np


def cache_key(*items):
    data = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def save_array(path, array):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(stream.name, path)


class EmbeddingStore:
    def __init__(self, encoder, directory, config):
        self.encoder = encoder
        self.directory = directory
        self.config = config
        directory.mkdir(parents=True, exist_ok=True)

    def encode(self, texts, batch_size=32):
        return np.asarray(self.encoder.encode(
            texts, normalize_embeddings=True, show_progress_bar=len(texts) > batch_size,
            batch_size=batch_size,
        ), dtype=np.float32)

    def cached(self, name, texts):
        key = cache_key(self.config.embedding_model, texts)
        path = self.directory / f"{name}-{key}.npy"
        if path.is_file():
            vectors = np.load(path, allow_pickle=False)
        else:
            vectors = self.encode(texts, self.config.batch_size)
            save_array(path, vectors)
        if vectors.ndim != 2 or len(vectors) != len(texts) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid embedding cache: {path}")
        return vectors
