import pandas as pd

from caesg.config import DatasetConfig
from caesg.data import FeatureEncoder, PrefixDataset
from caesg.model import CAESG


def example_frame():
    return pd.DataFrame({
        "case": ["one"] * 5 + ["two"] * 3,
        "activity": ["A", "B", "C", "A", "B", "C", "B", "A"],
        "resource": ["R1", "R2", None, "R1", "R2", "R2", "R1", "R1"],
        "amount": [1, 3, 5, 2, 8, 2, 1, 9],
        "duration": [0.0, 0.1, 0.2, 0.3, 0.5, 0.0, 0.2, 0.7],
        "start_duration": [0.0, 0.1, 0.3, 0.6, 1.1, 0.0, 0.2, 0.9],
    })


def sample_config():
    return DatasetConfig(
        "synthetic", "synthetic.csv", "case", "activity", "time",
        ["resource", "amount"], ["amount"],
    )


def setup_data():
    frame = example_frame()
    encoder = FeatureEncoder(sample_config(), ["A", "B", "C"], 4).fit(frame)
    return frame, encoder, PrefixDataset(encoder.transform_cases(frame))


def small_model(encoder, history_window=4, graph_layers=2):
    return CAESG(
        encoder.num_activities, encoder.attribute_vocab_sizes,
        encoder.duration_bin_count, encoder.elapsed_bin_count,
        embedding_dim=5, hidden_dim=9, graph_layers=graph_layers, dropout=0.0,
        history_window=history_window, attribute_names=encoder.attribute_cols,
        numeric_attribute_names=[
            name for name in encoder.attribute_cols
            if name in encoder.config.numeric_attribute_cols
        ],
    )


def inputs(batch):
    return {key: value for key, value in batch.items() if key != "labels"}
