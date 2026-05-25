import os
import random
import warnings
import h5py
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from numpy.random import randint
from sklearn.preprocessing import OneHotEncoder
warnings.filterwarnings("ignore")

ALL_data = dict(
    Caltech101_7={'name': 'Caltech101_7', 'N': 1400, 'K': 7, 'V': 5, 'n_input': [1984, 512, 928, 254, 40]},
    HandWritten={'name': 'handwritten1031_v73', 'N': 2000, 'K': 10, 'V': 6, 'n_input': [240, 76, 216, 47, 64, 6]},
    Caltech101_20={'name': 'Caltech101_20', 'N': 2386, 'K': 20, 'V': 6, 'n_input': [48, 40, 254, 1984, 512, 928]},
    AWA={'name': 'AWA_73', 'N': 10158, 'K': 50, 'V': 7, 'n_input': [2688, 2000, 2000, 2000, 2000, 4096, 4096]},
    Scene_15={'name': 'Scene_15', 'N': 4485, 'K': 15, 'V': 3, 'n_input': [20, 59, 40]},
    ALOI_100={'name': 'ALOI', 'N': 10800, 'K': 100, 'V': 4, 'n_input': [77, 13, 64, 125]},
    EMNIST={'name': 'EMNIST_digits_4Views_v73', 'N': 280000, 'K': 10, 'V': 4, 'n_input': [944, 576, 512, 640]},
    YTF10_4={'name': 'YTF10_4', 'N': 38654, 'K': 10, 'V': 4, 'n_input': [944, 576, 512, 640]},
    BDGP={'name': 'BDGP', 'N': 2500, 'K': 5, 'V': 2, 'n_input': [1750, 79]},
    Reuters={'name': 'Reuters', 'N': 18758, 'K': 6, 'V': 5, 'n_input': [21531, 24892, 34251, 15506, 11547]}
)

BASE_PATH = './Dataset/'

def get_mask4(view_num, alldata_len, missing_rate):
    """
    Generate a missingness matrix.
    :param view_num: Number of views.
    :param alldata_len: Total number of data points.
    :param missing_rate: The rate of missingness.
    :return: A binary matrix of size (alldata_len, view_num) indicating missingness.
    """
    miss_mat = np.ones((alldata_len, view_num))  # 1 indicates complete, 0 indicates missing
    b = ((10 - 10 * missing_rate) / 10) * alldata_len
    miss_begin = int(b)  # Index from which to start introducing missingness
    for i in range(miss_begin, alldata_len):
        missdata = np.random.randint(0, high=view_num, size=view_num - 1)
        miss_mat[i, missdata] = 0  # Set missing views to 0

    miss_mat = torch.tensor(miss_mat, dtype=torch.int)

    return miss_mat, miss_begin  # The range for complete data is [0, miss_begin]
def form_incomplete_data(missrate, X, Y):
    size = len(Y[0])
    view_num = len(X)

    indices = np.arange(size)
    np.random.shuffle(indices)

    for v in range(view_num):
        X[v] = X[v][indices]
        Y[v] = Y[v][indices]

    mask, _ = get_mask4(view_num, size, missrate)

    index_complete = [[] for _ in range(view_num)]
    index_partial = [[] for _ in range(view_num)]

    for i in range(size):
        for j in range(view_num):
            if mask[i, j] == 1:
                index_complete[j].append(i)
            else:
                index_partial[j].append(i)

    filled_index_com = []
    max_len = max(len(idx) for idx in index_complete)

    for v in range(view_num):
        current_indices = index_complete[v]
        if len(current_indices) < max_len:
            diff = max_len - len(current_indices)
            padding = random.sample(current_indices, diff)
            filled_index_com.append(current_indices + padding)
        else:
            filled_index_com.append(current_indices)

    filled_X_complete = []
    filled_Y_complete = []

    for v in range(view_num):
        filled_X_complete.append(torch.from_numpy(X[v][filled_index_com[v]]))
        filled_Y_complete.append(Y[v][filled_index_com[v]])
        X[v] = torch.from_numpy(X[v])

    return X, Y, mask, filled_X_complete, filled_Y_complete, index_complete, index_partial


def process_view(view_data, label_len):
    if view_data.dtype == 'object' and view_data.size == 1:
        try:
            view_data = view_data.item()
        except Exception:
            pass

    if sp.issparse(view_data):
        view_data = view_data.toarray()

    if isinstance(view_data, np.matrix):
        view_data = np.asarray(view_data)

    view_data = np.array(view_data, dtype=np.float32)

    N, D = view_data.shape
    if N != label_len and D == label_len:
        view_data = view_data.T

    return MinMaxScaler().fit_transform(view_data)


def load_from_h5py(file_path):
    data = h5py.File(file_path, 'r')
    Label = np.array(data['Y']).T.reshape(-1)
    X, Y = [], []

    if 'X' in data:
        for i in range(data['X'].shape[1]):
            ref = data['X'][0, i]
            diff_view = np.array(data[ref]).T
            X.append(process_view(diff_view, Label.shape[0]))
            Y.append(Label)
    else:
        view_idx = 1
        while True:
            key = f'X{view_idx}' if f'X{view_idx}' in data else (f'x{view_idx}' if f'x{view_idx}' in data else None)
            if not key:
                break
            diff_view = np.array(data[key]).T
            X.append(process_view(diff_view, Label.shape[0]))
            Y.append(Label)
            view_idx += 1

    return X, Y


def load_from_scipy(file_path):
    data = sio.loadmat(file_path)

    label_keys = ['Y', 'y', 'Label', 'label', 'gnd', 'gt']
    Label = next((data[k] for k in label_keys if k in data), None)

    if Label is None:
        raise KeyError("Label key not found in dataset.")

    if Label.shape[0] < Label.shape[1]:
        Label = Label.T
    Label = Label.reshape(-1)

    X, Y = [], []
    if 'X' in data:
        X_cells = data['X']
        if X_cells.shape[0] > X_cells.shape[1]:
            X_cells = X_cells.T

        for i in range(X_cells.shape[1]):
            X.append(process_view(X_cells[0, i], Label.shape[0]))
            Y.append(Label)
    else:
        view_idx = 1
        while True:
            key = f'X{view_idx}' if f'X{view_idx}' in data else (f'x{view_idx}' if f'x{view_idx}' in data else None)
            if not key:
                break
            X.append(process_view(data[key], Label.shape[0]))
            Y.append(Label)
            view_idx += 1

    return X, Y

def load_data(dataset_config, missrate):
    file_path = os.path.join(BASE_PATH, dataset_config['name'] + ".mat")
    X, Y = [], []
    try:
        X, Y = load_from_h5py(file_path)
    except (OSError, AttributeError):
        try:
            X, Y = load_from_scipy(file_path)
        except Exception as e:
            raise e

    if not X:
        raise ValueError("Dataset loaded but no views found.")

    return form_incomplete_data(missrate, X, Y)