"""Main-run presets. Widths are ordered from the leaves upwards."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    widths: tuple[int, ...]


PRESETS = {
    "popqa": Preset((40,)),
    "hotpotqa": Preset((40, 8)),
    "2wikimultihop": Preset((40, 8)),
    "musique": Preset((40, 8)),
}


@dataclass(frozen=True)
class HyseRAGConfig:
    dataset_name: str
    embedding_model: str = "sentence-transformers/all-mpnet-base-v2"
    spacy_model: str = "en_core_web_trf"
    llm_model: str = "gpt-4o-mini"
    seed: int = 42
    epochs: int = 2000
    lr: float = 0.005
    weight_decay: float = 1e-4
    hid_dim: int = 256
    dropout: float = 0.5
    knn: int = 10
    virtual_knn: int = 8
    alpha: float = 0.01
    # The assignment layers use the same temperature in training and extraction.
    temperature: float = 0.1
    membership_threshold: float = 0.1
    entity_sim_threshold: float = 0.6
    gamma_coarse: float = 0.4
    gamma_fine: float = 0.6
    w_euclidean: float = 0.8
    w_hyperbolic: float = 0.2
    retrieval_top_k: int = 3
    batch_size: int = 128
    max_workers: int = 5

    @property
    def preset(self):
        return PRESETS[self.dataset_name]
