"""Entity extraction for the lexical component of the fine score."""

import json

from tqdm import tqdm

from .embedding_store import cache_key
from .utils import write_json


class SpacyNER:
    def __init__(self, model, device):
        import spacy

        if device.type == "cuda":
            spacy.prefer_gpu(device.index or 0)
        self.model = spacy.load(model)

    def extract(self, texts):
        for doc in self.model.pipe(texts, batch_size=32):
            yield {ent.text for ent in doc.ents if ent.label_ not in {"ORDINAL", "CARDINAL"}}

    def vocabulary(self, passages, directory, model):
        path = directory / f"entities-{cache_key(model, passages)}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        names = set()
        for entities in tqdm(self.extract(passages), total=len(passages), desc="Corpus NER"):
            names.update(entities)
        vocabulary = sorted(names)
        write_json(path, vocabulary)
        return vocabulary
