# IF-SSC: Incomplete Multi-view Fusion with Structural and Semantic Consistency

```

## 环境依赖

- Python >= 3.7
- PyTorch >= 1.8.0
- NumPy
- SciPy
- Scikit-learn
- h5py
- tqdm

安装依赖：
```bash
pip install torch numpy scipy scikit-learn h5py tqdm
```
## 使用方法

```bash
python train.py --dataset_name Caltech101_7 --missrate 0.7
```

## 实验结果

模型会自动运行5个不同的随机种子（0, 41, 42, 123, 114514），并输出统计结果：

```
================================================================================
实验结果汇总 (Mean ± Std):
================================================================================
ACC: XX.XX ± X.XX%
NMI: XX.XX ± X.XX%
ARI: XX.XX ± X.XX%
================================================================================
```

每次实验的详细结果会保存在 `results/` 目录下的CSV文件中。

## 配置文件

在 `configs.py` 中可以调整各数据集的超参数：

- `feature_dim`: 特征维度
- `semantic_dim`: 语义维度
- `hidden_dim`: 隐藏层维度
- `lambda_rec`: 重构损失权重
- `lambda_struct`: 结构一致性损失权重
- `lambda_semantic`: 全局引导损失权重
- `lambda_div`: 多样性损失权重
- `lr`: 学习率
- `batch_size`: 批次大小
- `epochs`: 训练轮数
- `pretrain_epochs`: 预训练轮数

