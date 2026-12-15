import argparse

import numpy as np
import torch
import torch.optim as optim
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs import DATASET_FILES, SEEDS, get_config
from datasets import IncompleteMultiViewDataset
from load_data import load_dataset
from loss import (
    diversity_loss,
    reconstruction_loss,
    sample_semantic_loss,
    structural_consistency_loss,
)
from metrics import evaluate_clustering, setup_seed
from network import IFSSCNetwork


@torch.no_grad()
def evaluate_model(model, views, mask, labels, batch_size, seed, device):
    model.eval()
    num_samples = views[0].shape[0]
    fused_all = torch.zeros(num_samples, model.semantic_dim, device=device)
    mask_dev = mask.to(device=device, dtype=torch.float32)

    num_batches = int(np.ceil(num_samples / batch_size))
    for i in range(num_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, num_samples)
        xs_batch = [v[start:end].to(device=device, dtype=torch.float32) for v in views]
        mask_batch = mask_dev[start:end]
        _, _, _, s_batch, _ = model(xs_batch, mask_batch)
        if s_batch is not None:
            fused_all[start:end] = s_batch

    feats = fused_all.cpu().numpy()
    num_clusters = len(np.unique(labels))
    kmeans = KMeans(n_clusters=num_clusters, n_init=20, random_state=seed)
    y_pred = kmeans.fit_predict(feats)
    return evaluate_clustering(labels, y_pred)


def run_single_seed(args, seed):
    setup_seed(seed)
    cfg = get_config(args.dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    views, labels, mask = load_dataset(args.dataset, args.missrate, data_dir=args.data_dir)
    dataset = IncompleteMultiViewDataset(views, labels, mask)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, drop_last=False)

    model = IFSSCNetwork(
        views=len(views),
        input_dims=[v.shape[1] for v in views],
        feature_dim=cfg["feature_dim"],
        semantic_dim=cfg["semantic_dim"],
        hidden_dim=cfg["hidden_dim"],
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg["epochs"], 1), eta_min=1e-5
    )

    # Stage 1: Reconstruction pre-training
    if cfg["pretrain_epochs"] > 0 and cfg["lambda_rec"] > 0.0:
        for _ in tqdm(range(cfg["pretrain_epochs"]), desc=f"Pretrain (seed={seed})", leave=False):
            model.train()
            for xs, _, batch_mask in loader:
                xs = [x.to(device=device, dtype=torch.float32) for x in xs]
                batch_mask = batch_mask.to(device=device, dtype=torch.float32)
                _, _, xrs, _, _ = model(xs, batch_mask)
                loss = cfg["lambda_rec"] * reconstruction_loss(xs, xrs, batch_mask)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    # Stage 2: Joint optimization
    best_acc, best_nmi, best_ari = -1.0, 0.0, 0.0
    for epoch in tqdm(range(cfg["epochs"]), desc=f"Train (seed={seed})"):
        model.train()
        for xs, _, batch_mask in loader:
            xs = [x.to(device=device, dtype=torch.float32) for x in xs]
            batch_mask = batch_mask.to(device=device, dtype=torch.float32)

            _, hs, xrs, fused_s, _ = model(xs, batch_mask)

            l_rec = reconstruction_loss(xs, xrs, batch_mask)
            l_struct = structural_consistency_loss(fused_s, hs, batch_mask)
            l_sem = sample_semantic_loss(fused_s, hs, batch_mask, temperature=cfg["tau"])
            l_div = diversity_loss(fused_s)

            loss = (
                cfg["lambda_rec"] * l_rec
                + cfg["lambda_struct"] * l_struct
                + cfg["lambda_semantic"] * l_sem
                + cfg["lambda_div"] * l_div
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        if (epoch + 1) % 10 == 0 or (epoch + 1) == 1 or (epoch + 1) == cfg["epochs"]:
            acc, nmi, ari = evaluate_model(
                model, views, mask, labels, cfg["batch_size"], seed, device
            )
            if acc > best_acc:
                best_acc, best_nmi, best_ari = acc, nmi, ari

        scheduler.step()

    return best_acc, best_nmi, best_ari


def parse_args():
    parser = argparse.ArgumentParser(description="IF-SSC")
    parser.add_argument(
        "--dataset",
        type=str,
        default="HandWritten",
        choices=list(DATASET_FILES.keys()),
    )
    parser.add_argument("--missrate", type=float, default=0.5)
    parser.add_argument("--data_dir", type=str, default="./Dataset")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    seeds = [args.seed] if args.seed is not None else SEEDS

    accs, nmis, aris = [], [], []
    for idx, seed in enumerate(seeds, start=1):
        print(f"\n[{idx}/{len(seeds)}] Dataset={args.dataset} | eta={args.missrate} | seed={seed}")
        acc, nmi, ari = run_single_seed(args, seed)
        accs.append(acc * 100.0)
        nmis.append(nmi * 100.0)
        aris.append(ari * 100.0)
        print(f"ACC: {acc * 100:.2f}%, NMI: {nmi * 100:.2f}%, ARI: {ari * 100:.2f}%")

    ddof = 1 if len(seeds) > 1 else 0
    print("\n" + "=" * 56)
    print(f"{args.dataset} (eta={args.missrate}, {len(seeds)} runs):")
    print(f"  ACC: {np.mean(accs):.2f} +/- {np.std(accs, ddof=ddof):.2f}%")
    print(f"  NMI: {np.mean(nmis):.2f} +/- {np.std(nmis, ddof=ddof):.2f}%")
    print(f"  ARI: {np.mean(aris):.2f} +/- {np.std(aris, ddof=ddof):.2f}%")
    print("=" * 56)


if __name__ == "__main__":
    main()
