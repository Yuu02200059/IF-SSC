# IF-SSC

PyTorch implementation of **Imputation-Free Incomplete Multi-View Clustering via Semantic and Structural Consistency (IF-SSC)**.

## Requirements

```bash
pip install -r requirements.txt
```

## Datasets

`handwritten1031_v73.mat` (`HandWritten`) and `Caltech-5V.mat` (`Caltech101_7`) are included in `./Dataset/`.
For the other two benchmarks, place `ALOI.mat` (`ALOI_100`) and `BDGP.mat` (`BDGP`) in `./Dataset/`.

## Usage

```bash
python train.py --dataset HandWritten --missrate 0.5
python train.py --dataset Caltech101_7 --missrate 0.5
python train.py --dataset ALOI_100 --missrate 0.5
python train.py --dataset BDGP --missrate 0.5
```

Pass `--seed 42` to run a single seed instead of the default 5 runs.
