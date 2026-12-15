import torch
from torch.utils.data import Dataset


class IncompleteMultiViewDataset(Dataset):
    def __init__(self, view_tensors, labels, mask):
        self.view_tensors = view_tensors
        self.labels = labels
        self.mask = torch.as_tensor(mask, dtype=torch.float32)
        self.num_views = len(view_tensors)

    def __getitem__(self, index):
        xs = [self.view_tensors[v][index] for v in range(self.num_views)]
        return xs, self.labels[index], self.mask[index]

    def __len__(self):
        return self.view_tensors[0].shape[0]
