SEEDS = [0, 41, 42, 43, 114514]

DATASET_FILES = {
    "HandWritten": "handwritten1031_v73.mat",
    "Caltech101_7": "Caltech-5V.mat",
    "ALOI_100": "ALOI.mat",
    "BDGP": "BDGP.mat",
}

DEFAULT_CONFIG = {
    "hidden_dim": 512,
    "lambda_rec": 1.0,
    "lambda_struct": 1.0,
    "lambda_semantic": 0.05,
    "lambda_div": 0.5,
    "tau": 0.5,
    "batch_size": 256,
    "pretrain_epochs": 50,
    "epochs": 100,
}

DATASET_OVERRIDES = {
    "HandWritten": {"feature_dim": 256, "semantic_dim": 128, "lr": 1e-3},
    "Caltech101_7": {"feature_dim": 256, "semantic_dim": 128, "lr": 1e-3},
    "ALOI_100": {"feature_dim": 512, "semantic_dim": 256, "lr": 1e-3},
    "BDGP": {"feature_dim": 512, "semantic_dim": 256, "lr": 1e-4},
}


def get_config(dataset_name):
    if dataset_name not in DATASET_OVERRIDES:
        raise KeyError(
            f"Unknown dataset '{dataset_name}'. Supported: {list(DATASET_OVERRIDES.keys())}"
        )
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(DATASET_OVERRIDES[dataset_name])
    return cfg
