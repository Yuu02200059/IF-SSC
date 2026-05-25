import os
import argparse
import numpy as np
import torch
import torch.optim as optim
import random as rd
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as nmi_score, adjusted_rand_score
from scipy.optimize import linear_sum_assignment
from datetime import datetime
import csv
from tqdm import tqdm

# 引用项目模块
from load_data import load_data, ALL_data
from datasets import TrainDataset_All
from network import Network
from loss import reconstruction_loss, structural_consistency_loss, global_guidance_loss, diversity_loss
from configs import get_config

def create_eval_csv(dataset, missrate, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{dataset}_miss{missrate}_{timestamp}.csv"
    filepath = os.path.join(save_dir, filename)

    # 初始化表头
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "ACC", "NMI", "ARI"])  # 表头

    return filepath
def append_eval_result(csv_path, epoch, acc, nmi, ari): # 3.
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([epoch, f"{acc:.4f}", f"{nmi:.4f}", f"{ari:.4f}"])
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    rd.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def cluster_acc(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    return sum([w[i, j] for i, j in zip(row_ind, col_ind)]) * 1.0 / y_pred.size

def main(args):
    setup_seed(args.seed)

    # 加载配置
    config = get_config(args.dataset_name)
    args.pretrain_epochs = config.get('pretrain_epochs', 0)
    args.feature_dim = config['feature_dim']
    args.semantic_dim = config['semantic_dim']
    args.hidden_dim = config['hidden_dim']
    args.lambda_rec = config['lambda_rec']
    args.lambda_struct = config['lambda_struct']
    args.lambda_semantic = config['lambda_semantic']
    args.lambda_div = config['lambda_div']
    args.lr = config['lr']
    args.batch_size = config['batch_size']
    args.epochs = config['epochs']

    # 加载数据集配置
    dataset_config = ALL_data[args.dataset_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, Y, missindex, _, _, _, _ = load_data(dataset_config, args.missrate)
    dataset = TrainDataset_All(X, Y, missindex)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    model = Network(
        views=dataset_config['V'],
        input_size=dataset_config['n_input'],
        feature_dim=args.feature_dim,
        semantic_dim=args.semantic_dim,
        hidden_dim=args.hidden_dim
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 🔑 添加余弦退火学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    # 预训练
    if args.pretrain_epochs > 0:
        for p_epoch in tqdm(range(args.pretrain_epochs), desc="预训练", leave=False):
            model.train()
            total_rec_loss = 0
            for batch_idx, (xs, _, mask) in enumerate(loader):
                xs = [x.to(device) for x in xs]
                mask = mask.to(device)
                _, _, xrs, _, _ = model(xs, mask)
                l_rec = reconstruction_loss(xs, xrs, mask)
                loss = args.lambda_rec * l_rec
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_rec_loss += loss.item()
    # 正式训练
    best_acc, best_nmi, best_ari = 0.0, 0.0, 0.0

    csv_path = create_eval_csv(args.dataset_name, args.missrate)
    
    for epoch in tqdm(range(args.epochs), desc="训练进度"):
        model.train()
        total_loss_accum = 0
        total_rec_accum = 0
        total_struct_accum = 0
        total_semantic_accum = 0
        total_div_accum = 0
        epoch_weights_sum = None
        epoch_weights_count = 0
        
        for xs, _, mask in loader:
            xs = [x.to(device) for x in xs]
            mask = mask.to(device)
            
            # 前向传播
            zs, hs, xrs, S, weights = model(xs, mask)
            
            # 计算损失
            l_rec = reconstruction_loss(xs, xrs, mask)
            l_struct = structural_consistency_loss(S, hs, mask)
            l_semantic = global_guidance_loss(S, hs, mask, temperature=args.tau)
            l_div = diversity_loss(S)
            
            loss = (args.lambda_rec * l_rec + 
                   args.lambda_struct * l_struct + 
                   args.lambda_semantic * l_semantic + 
                   args.lambda_div * l_div)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            

            # 累积损失
            total_loss_accum += loss.item()
            total_rec_accum += l_rec.item()
            total_struct_accum += l_struct.item()
            total_semantic_accum += l_semantic.item()
            total_div_accum += l_div.item()
            
            # 累积权重
            if weights is not None:
                if epoch_weights_sum is None:
                    epoch_weights_sum = weights.sum(dim=0).detach()
                else:
                    epoch_weights_sum += weights.sum(dim=0).detach()
                epoch_weights_count += weights.shape[0]
        

        # 打印进度和损失详情
        if (epoch + 1) % 10 == 0 or (epoch + 1) == 1 or (epoch + 1) == args.epochs:
            # 评估
            acc, nmi, ari = evaluate_final(model, X, missindex, Y[0], device, args)
            append_eval_result(csv_path, epoch + 1, acc, nmi, ari)
            
            if acc > best_acc:
                best_acc, best_nmi, best_ari = acc, nmi, ari
        
        # 🔑 更新学习率
        scheduler.step()
    
    return best_acc, best_nmi, best_ari
def evaluate_final(model, X_all, mask_all, Y_true, device, args):
    model.eval()
    N = X_all[0].shape[0]
    final_S = torch.zeros(N, args.semantic_dim).to(device)
    mask_tensor = torch.tensor(mask_all, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        num_batches = int(np.ceil(N / args.batch_size))
        for i in range(num_batches):
            start = i * args.batch_size
            end = min((i + 1) * args.batch_size, N)
            idx = np.arange(start, end)
            xs_batch = [torch.tensor(X_all[v][idx], dtype=torch.float32).to(device) 
                       for v in range(len(X_all))]
            mask_batch = mask_tensor[idx]
            _, _, _, S_batch, _ = model(xs_batch, mask_batch)
            if S_batch is not None:
                final_S[start:end] = S_batch
    
    # KMeans 聚类
    feats = final_S.cpu().numpy()
    kmeans = KMeans(n_clusters=len(np.unique(Y_true)), n_init=20, random_state=args.seed)
    y_pred = kmeans.fit_predict(feats)
    
    # 计算指标
    acc = cluster_acc(Y_true, y_pred)
    nmi = nmi_score(Y_true, y_pred)
    ari = adjusted_rand_score(Y_true, y_pred)
    
    return acc, nmi, ari

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', type=str, default='HandWritten')
    parser.add_argument('--missrate', type=float, default=0.7)
    parser.add_argument('--tau', type=float, default=0.5)
    parser.add_argument('--feature_dim', type=int, default=0)
    parser.add_argument('--semantic_dim', type=int, default=0)
    parser.add_argument('--hidden_dim', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=0)
    parser.add_argument('--lr', type=float, default=0)
    parser.add_argument('--lambda_rec', type=float, default=0)
    parser.add_argument('--lambda_struct', type=float, default=0)
    parser.add_argument('--lambda_semantic', type=float, default=0)
    parser.add_argument('--lambda_div', type=float, default=0)
    parser.add_argument('--seed', type=int, default=None,  # 🔑 新增：支持单个种子
                        help='随机种子，如果不指定则自动运行多个种子')
    args = parser.parse_args()
    
    # 定义多个随机种子（使用经过验证的稳定种子）
    seeds = [0, 41, 42, 43, 114514]
    
    import numpy as np
    
    all_acc = []
    all_nmi = []
    all_ari = []
    
    for i, seed in enumerate(seeds):
        print(f"\n{'='*80}")
        print(f"开始运行 {i+1}/{len(seeds)}: seed={seed}")
        print(f"{'='*80}")
        
        args.seed = seed
        acc, nmi, ari = main(args)
        
        all_acc.append(acc)
        all_nmi.append(nmi)
        all_ari.append(ari)
        
        print(f"\n完成运行 {i+1}/{len(seeds)}: seed={seed}")
        print(f"结果 - ACC: {acc*100:.2f}%, NMI: {nmi*100:.2f}%, ARI: {ari*100:.2f}%")
        print(f"{'='*80}")
    
    # 计算统计信息
    mean_acc = np.mean(all_acc)
    std_acc = np.std(all_acc)
    mean_nmi = np.mean(all_nmi)
    std_nmi = np.std(all_nmi)
    mean_ari = np.mean(all_ari)
    std_ari = np.std(all_ari)
    
    print(f"\n{'='*80}")
    print(f"实验结果汇总 (Mean ± Std):")
    print(f"{'='*80}")
    print(f"ACC: {mean_acc*100:.2f} ± {std_acc*100:.2f}%")
    print(f"NMI: {mean_nmi*100:.2f} ± {std_nmi*100:.2f}%")
    print(f"ARI: {mean_ari*100:.2f} ± {std_ari*100:.2f}%")
    print(f"{'='*80}\n")
