import os
import warnings

import h5py
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
from sklearn.preprocessing import MinMaxScaler

from configs import DATASET_FILES

warnings.filterwarnings("ignore")


def _process_view(view_data, num_samples):
    if getattr(view_data, "dtype", None) == "object" and view_data.size == 1:
        try:
            view_data = view_data.item()
        except Exception:
            pass

    if sp.issparse(view_data):
        view_data = view_data.toarray()
    if isinstance(view_data, np.matrix):
        view_data = np.asarray(view_data)

    view_data = np.array(view_data, dtype=np.float32)
    if view_data.shape[0] != num_samples and view_data.shape[1] == num_samples:
        view_data = view_data.T

    return MinMaxScaler().fit_transform(view_data).astype(np.float32)


def _load_from_h5py(file_path):
    with h5py.File(file_path, "r") as data:
        labels = np.array(data["Y"]).T.reshape(-1)
        views = []
        if "X" in data:
            for i in range(data["X"].shape[1]):
                ref = data["X"][0, i]
                arr = np.array(data[ref]).T
                views.append(_process_view(arr, labels.shape[0]))
        else:
            view_idx = 1
            while True:
                key = (
                    f"X{view_idx}"
                    if f"X{view_idx}" in data
                    else (f"x{view_idx}" if f"x{view_idx}" in data else None)
                )
                if key is None:
                    break
                arr = np.array(data[key]).T
                views.append(_process_view(arr, labels.shape[0]))
                view_idx += 1
    return views, labels


def _load_from_scipy(file_path):
    data = sio.loadmat(file_path)
    label_keys = ["Y", "y", "Label", "label", "gnd", "gt"]
    labels = next((data[k] for k in label_keys if k in data), None)
    if labels is None:
        raise KeyError(f"No label key found in {file_path}.")
    if labels.shape[0] < labels.shape[1]:
        labels = labels.T
    labels = labels.reshape(-1)

    views = []
    if "X" in data:
        x_cells = data["X"]
        if x_cells.shape[0] > x_cells.shape[1]:
            x_cells = x_cells.T
        for i in range(x_cells.shape[1]):
            views.append(_process_view(x_cells[0, i], labels.shape[0]))
    else:
        view_idx = 1
        while True:
            key = (
                f"X{view_idx}"
                if f"X{view_idx}" in data
                else (f"x{view_idx}" if f"x{view_idx}" in data else None)
            )
            if key is None:
                break
            views.append(_process_view(data[key], labels.shape[0]))
            view_idx += 1
    return views, labels


def generate_missing_mask(num_views, num_samples, missing_rate):
    mask = np.ones((num_samples, num_views), dtype=np.int64)
    if missing_rate <= 0.0:
        return torch.tensor(mask, dtype=torch.int)

    miss_begin = int(((10.0 - 10.0 * missing_rate) / 10.0) * num_samples)
    for i in range(miss_begin, num_samples):
        dropped = np.random.randint(0, high=num_views, size=num_views - 1)
        mask[i, dropped] = 0

    return torch.tensor(mask, dtype=torch.int)


def load_dataset(dataset_name, missing_rate, data_dir="./Dataset"):
    if dataset_name not in DATASET_FILES:
        raise KeyError(
            f"Unknown dataset '{dataset_name}'. Supported: {list(DATASET_FILES.keys())}"
        )

    filename = DATASET_FILES[dataset_name]
    file_path = os.path.join(data_dir, filename)
    if not os.path.isfile(file_path):
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}. Please place '{filename}' in '{data_dir}'."
        )

    try:
        views_np, labels = _load_from_h5py(file_path)
    except (OSError, AttributeError):
        views_np, labels = _load_from_scipy(file_path)

    if not views_np:
        raise ValueError(f"No views loaded from {file_path}.")

    num_samples = len(labels)
    perm = np.arange(num_samples)
    np.random.shuffle(perm)

    views_tensors = [torch.from_numpy(v[perm]) for v in views_np]
    labels = labels[perm]
    mask = generate_missing_mask(len(views_tensors), num_samples, missing_rate)
    return views_tensors, labels, mask
