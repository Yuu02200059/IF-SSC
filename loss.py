import torch
import torch.nn.functional as F


# 1. 重构损失
def reconstruction_loss(xs, xrs, mask, verbose=False):
    loss = 0.0
    valid_views = 0
    V = len(xs)
    for v in range(V):
        mask_v = mask[:, v]
        idx = mask_v.nonzero(as_tuple=True)[0]
        if len(idx) == 0:
            continue
        mse = F.mse_loss(xrs[v][idx], xs[v][idx], reduction='mean')
        loss += mse
        valid_views += 1

    return loss / (valid_views + 1e-8)

# 3. [新增] 全局引导损失 (ITGG Loss)
def global_guidance_loss(S, hs_list, mask, temperature=0.5, verbose=False):
    """
    最大化 S 与 H^v 的互信息 (通过 InfoNCE 实现)
    """
    total_loss = 0.0
    valid_views_count = 0
    device = mask.device

    # S 必须归一化
    S = F.normalize(S, p=2, dim=1)

    for v, h in enumerate(hs_list):
        if h is None: continue

        # 只计算该视图存在的样本
        mask_v = mask[:, v]
        idx = mask_v.nonzero(as_tuple=True)[0]
        if len(idx) == 0: continue

        s_sub = S[idx]  # 全局
        h_sub = h[idx]  # 局部

        # InfoNCE: 正样本是对角线 (同一个样本的 S 和 H)
        logits = torch.matmul(s_sub, h_sub.T) / temperature
        labels = torch.arange(s_sub.shape[0]).to(device)

        l_v = F.cross_entropy(logits, labels)
        total_loss += l_v
        valid_views_count += 1

    if valid_views_count == 0:
        return torch.tensor(0.0, device=device)

    return total_loss / valid_views_count

def structural_consistency_loss(S, hs_list, mask, verbose=False):
    """
    不再强迫特征值对齐，而是强迫"样本间的相似度关系"对齐。
    解决 Scene-15 异质视图无法点对点匹配的问题。
    
    🔑 修复：只对存在的样本计算相似度矩阵，避免缺失样本污染
    """
    device = S.device
    total_loss = 0.0
    valid_views = 0

    # 1. 计算全局 S 的关系矩阵 P (作为 Target)
    S = F.normalize(S, p=2, dim=1)
    S_sim = torch.matmul(S, S.t())
    # 使用 Softmax 变成概率分布，温度系数设为 1.0
    P_target = F.softmax(S_sim, dim=1).detach()  # Detach! 我们希望 H 向 S 学习

    # 2. 遍历每个视图
    for v, h in enumerate(hs_list):
        if h is None: continue

        # 🔑 只对存在的样本计算
        mask_v = mask[:, v]
        if mask_v.sum() == 0: continue
        
        # 🔑 关键修复：只选择存在的样本，避免缺失样本污染相似度矩阵
        idx = mask_v.nonzero(as_tuple=True)[0]  # 存在的样本索引
        h_valid = h[idx]  # (N_valid, D)
        
        h_valid = F.normalize(h_valid, p=2, dim=1)
        H_sim = torch.matmul(h_valid, h_valid.t())  # (N_valid, N_valid)
        Q_pred = F.softmax(H_sim, dim=1)
        
        # 同样只取对应行的 P_target
        P_target_valid = P_target[idx][:, idx]  # (N_valid, N_valid)
        
        # 🔑 关键修复：子矩阵切片破坏了概率归一化，需要重新归一化
        P_target_valid = P_target_valid / (P_target_valid.sum(dim=1, keepdim=True) + 1e-8)

        # KL 散度: KL(P || Q)
        kl_div = F.kl_div(Q_pred.log(), P_target_valid, reduction='batchmean')
        
        # 🔑 防止数值误差导致负值
        kl_div = torch.clamp(kl_div, min=0.0)

        total_loss += kl_div
        valid_views += 1

    if valid_views == 0:
        return torch.tensor(0.0).to(device)

    return total_loss / valid_views

def diversity_loss(H, gamma=1.0):
    # H: (Batch, Dim)
    batch_size = H.shape[0]
    dim = H.shape[1]
    device = H.device

    # 1. 计算标准差 (Standard Deviation)
    # epsilon 防止 sqrt(0)
    std_H = torch.sqrt(H.var(dim=0) + 1e-4)  # (Dim,)

    # 2. 方差损失 (Variance Loss) - Eq. 6
    # 强迫每个维度的标准差至少为 gamma
    # relu(gamma - std)
    std_loss = torch.mean(F.relu(gamma - std_H))

    # 3. 计算协方差矩阵 (Covariance Matrix) - Eq. 7
    # 先去均值
    H_centered = H - H.mean(dim=0)
    # Cov = (H.T @ H) / (N - 1)
    cov_H = (H_centered.t() @ H_centered) / (batch_size - 1)

    # 4. 协方差损失 (Covariance Loss) - Eq. 8
    # 惩罚非对角线元素 (off-diagonal)
    # 也就是把对角线变成0，然后算平方和
    off_diag_mask = ~torch.eye(dim, dtype=torch.bool, device=device)
    cov_loss = (cov_H[off_diag_mask] ** 2).mean()

    # 总损失 = 方差项 + 协方差项
    # 通常这两个项的权重是 1:1，或者协方差项权重大一点
    return std_loss + cov_loss
