import torch
import torch.nn.functional as F


def reconstruction_loss(xs, xrs, mask):
    """View-specific reconstruction loss (Eq. 1)."""
    device = mask.device
    total_loss = torch.tensor(0.0, device=device)
    valid_views = 0

    for v in range(len(xs)):
        idx = (mask[:, v] > 0).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        total_loss = total_loss + F.mse_loss(xrs[v][idx], xs[v][idx], reduction="mean")
        valid_views += 1

    return total_loss / (valid_views + 1e-8)


def diversity_loss(S, eps=1e-4):
    """Batch-level diversity loss on fused representations (Eq. 5)."""
    batch_size, dim = S.shape
    if batch_size < 2:
        return S.sum() * 0.0

    std_per_dim = torch.sqrt(S.var(dim=0, unbiased=True) + eps)
    upper_bound = (batch_size / ((batch_size - 1) * dim) + eps) ** 0.5
    return F.relu(std_per_dim.new_tensor(upper_bound) - std_per_dim.mean())


def sample_semantic_loss(S, hs_list, mask, temperature=0.5):
    """Sample-level semantic guidance loss (Eq. 6)."""
    device = mask.device
    total_loss = torch.tensor(0.0, device=device)
    valid_views = 0

    S_norm = F.normalize(S, p=2, dim=1)
    for v, h in enumerate(hs_list):
        if h is None:
            continue
        idx = (mask[:, v] > 0).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue

        s_sub = S_norm[idx]
        h_sub = h[idx]
        logits = torch.matmul(s_sub, h_sub.t()) / temperature
        targets = torch.arange(s_sub.shape[0], device=device)

        total_loss = total_loss + F.cross_entropy(logits, targets)
        valid_views += 1

    if valid_views == 0:
        return torch.tensor(0.0, device=device)
    return total_loss / valid_views


def structural_consistency_loss(S, hs_list, mask):
    """Structure-level consistency loss (Eqs. 7-9)."""
    device = S.device
    total_loss = torch.tensor(0.0, device=device)
    valid_views = 0

    S_norm = F.normalize(S, p=2, dim=1)
    P_target = F.softmax(torch.matmul(S_norm, S_norm.t()), dim=1).detach()

    for v, h in enumerate(hs_list):
        if h is None:
            continue
        idx = (mask[:, v] > 0).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue

        h_valid = F.normalize(h[idx], p=2, dim=1)
        Q_pred = F.softmax(torch.matmul(h_valid, h_valid.t()), dim=1)

        P_valid = P_target[idx][:, idx]
        P_valid = P_valid / (P_valid.sum(dim=1, keepdim=True) + 1e-8)

        kl_div = F.kl_div(Q_pred.log(), P_valid, reduction="batchmean")
        total_loss = total_loss + torch.clamp(kl_div, min=0.0)
        valid_views += 1

    if valid_views == 0:
        return torch.tensor(0.0, device=device)
    return total_loss / valid_views
