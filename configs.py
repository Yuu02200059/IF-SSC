# configs.py


CONFIGS = {

    'HandWritten': {
        'feature_dim': 256,
        'semantic_dim': 128,
        'hidden_dim': 512,
        'lambda_struct': 1.0,
        'lambda_rec': 1.0,
        'lambda_semantic': 0.05,  # 大幅降低，让其他损失发挥作用
        'lambda_div': 0.5,        # 提高多样性约束
        'lr': 1e-3,
        'batch_size': 256,
        'epochs': 100,
        'pretrain_epochs': 50  # 从50增加到100，大幅提高稳定性
    },
    'Caltech101_7': {
        'feature_dim': 256,
        'semantic_dim': 128,
        'hidden_dim': 512,
        'lambda_rec': 1,
        'lambda_struct': 1,
        'lambda_semantic': 0.05,
        'lambda_div': 0.5,
        'lr': 1e-3,
        'batch_size': 256,
        'epochs': 100,
        'pretrain_epochs': 50
    },
    'ALOI_100': {
        'feature_dim': 512,
        'semantic_dim': 256,
        'hidden_dim': 512,
        'lambda_rec': 1,
        'lambda_struct': 1,
        'lambda_semantic': 0.05,
        'lambda_div': 0.5,
        'lr': 1e-3,
        'batch_size': 256,
        'epochs': 100,
        'pretrain_epochs':50
    },
    'BDGP': {
        'feature_dim': 512,
        'semantic_dim': 256,
        'hidden_dim': 512,
        'lambda_rec': 1,
        'lambda_struct': 1.0,
        'lambda_semantic': 0.05,
        'lambda_div': 0.5,
        'lr': 1e-4,
        'batch_size': 256,
        'epochs': 100,
        'pretrain_epochs':50
    },
}
def get_config(dataset_name):
    """根据数据集名称返回配置字典，如果不存在则返回默认"""
    if dataset_name in CONFIGS:
        return CONFIGS[dataset_name]
    else:
        raise KeyError(f"未找到 [{dataset_name}] 的配置")