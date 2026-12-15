import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, input_dim, feature_dim, hidden_dim=512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    def __init__(self, input_dim, feature_dim, hidden_dim=512):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, z):
        return self.decoder(z)


class Projector(nn.Module):
    def __init__(self, feature_dim, semantic_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, semantic_dim),
        )

    def forward(self, z):
        return F.normalize(self.net(z), p=2, dim=1)


class AttentionFusion(nn.Module):
    """Masked attention fusion (Eqs. 2-4)."""

    def __init__(self, semantic_dim):
        super().__init__()
        self.attention_net = nn.Sequential(
            nn.Linear(semantic_dim, 64),
            nn.LayerNorm(64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, hs_list, mask):
        batch_size = mask.shape[0]
        device = mask.device

        semantic_dim = next((h.shape[1] for h in hs_list if h is not None), 0)
        if semantic_dim == 0:
            return None, None

        scores_list = []
        valid_hs_list = []
        for h in hs_list:
            if h is None:
                valid_hs_list.append(torch.zeros(batch_size, semantic_dim, device=device))
                scores_list.append(torch.full((batch_size, 1), -1e9, device=device))
            else:
                scores_list.append(self.attention_net(h))
                valid_hs_list.append(h)

        scores = torch.cat(scores_list, dim=1)
        stacked_hs = torch.stack(valid_hs_list, dim=1)

        mask_float = (mask > 0).float()
        masked_scores = scores + (1.0 - mask_float) * (-1e9)
        weights = F.softmax(masked_scores, dim=1)

        fused_s = torch.sum(stacked_hs * weights.unsqueeze(2), dim=1)
        return fused_s, weights


class IFSSCNetwork(nn.Module):
    def __init__(self, views, input_dims, feature_dim, semantic_dim, hidden_dim=512):
        super().__init__()
        self.views = views
        self.encoders = nn.ModuleList(
            [Encoder(input_dims[v], feature_dim, hidden_dim) for v in range(views)]
        )
        self.decoders = nn.ModuleList(
            [Decoder(input_dims[v], feature_dim, hidden_dim) for v in range(views)]
        )
        self.projectors = nn.ModuleList(
            [Projector(feature_dim, semantic_dim) for v in range(views)]
        )
        self.semantic_dim = semantic_dim
        self.fusion_module = AttentionFusion(semantic_dim)

    def forward(self, xs, mask=None):
        zs, hs, xrs = [], [], []
        for v in range(self.views):
            x = xs[v]
            if x is None or x.numel() == 0:
                zs.append(None)
                hs.append(None)
                xrs.append(None)
                continue

            x_masked = x * mask[:, v].unsqueeze(1) if mask is not None else x
            z = self.encoders[v](x_masked)
            h = self.projectors[v](z)
            xr = self.decoders[v](z)

            zs.append(z)
            hs.append(h)
            xrs.append(xr)

        fused_s, weights = (None, None)
        if mask is not None:
            fused_s, weights = self.fusion_module(hs, mask)

        return zs, hs, xrs, fused_s, weights
