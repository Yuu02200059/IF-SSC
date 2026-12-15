import os
import random

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def cluster_acc(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    assert y_pred.size == y_true.size

    _, y_true_norm = np.unique(y_true, return_inverse=True)
    _, y_pred_norm = np.unique(y_pred, return_inverse=True)
    dim = int(max(y_pred_norm.max(), y_true_norm.max()) + 1)

    contingency = np.zeros((dim, dim), dtype=np.int64)
    for pred_i, true_i in zip(y_pred_norm, y_true_norm):
        contingency[pred_i, true_i] += 1

    row_ind, col_ind = linear_sum_assignment(contingency.max() - contingency)
    return float(contingency[row_ind, col_ind].sum()) / float(y_pred_norm.size)


def evaluate_clustering(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    acc = cluster_acc(y_true, y_pred)
    nmi = float(normalized_mutual_info_score(y_true, y_pred))
    ari = float(adjusted_rand_score(y_true, y_pred))
    return acc, nmi, ari
