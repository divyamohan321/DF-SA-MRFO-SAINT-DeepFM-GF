# DF-SA-MRFO-SAINT-DeepFM-GF


> **SAINT-DeepFM with Gated Feature Fusion Tuned by Diversity-Feedback and Success-Adaptive Manta Ray Foraging Optimization for Pregnancy Status Classification on Tabular Data**

The framework combines a **SAINT** branch (self-attention and inter-sample attention) with a **DeepFM** branch (first-order, factorization-machine and deep components). The two branches are joined by an **adaptive gated feature fusion** module with a residual pathway, followed by a classification head. Hyperparameters are selected by **DF-SA-MRFO**, a Manta Ray Foraging Optimization variant that adds diversity feedback, success-adaptive search and stagnation-aware relocation, using validation loss as the fitness function.

## Repository structure

```
DF-SA-MRFO-SAINT-DeepFM-GF/
├── notebooks/
│   ├── SAINT_DeepFM_DF_SA.ipynb                        # EDA, model, DF-SA-MRFO search, final training, test evaluation, Kernel SHAP, timing
│   ├── Optimizer_comparison.ipynb                      # Equal-budget comparison of DF-SA-MRFO with other optimizers
│   ├── Optimization_Contribution.ipynb                 # Manual config vs standard MRFO vs DF-SA-MRFO (six seeds)
│   ├── Component_Contribution.ipynb                    # Ablation: SAINT → + DeepFM → + gated fusion (six seeds, Wilcoxon + Holm)
│   ├── Fusion_Strategy_Analysis.ipynb                  # Concatenation, averaging, scalar, static gate, adaptive gate + gate distribution
│   ├── Baseline.ipynb                                  # 14 default and 10 tuned baselines (ML, deep tabular, CTR models)
│   ├── Sensitivity_Calibration.ipynb                   # McNemar tests, calibration and probabilistic quality, inference context
│   ├── Five_Fold.ipynb                                 # Stratified five-fold cross-validation
│   └── Sensitivity_Analysis_Reduced_Attributes.ipynb   # Sensitivity analysis without pregnancy-responsive attributes
├── configs/
│   ├── dfsa_mrfo_config.json                           # Hyperparameters selected by DF-SA-MRFO
│   └── equal_budget_config.json                        # Configuration selected in the equal-budget comparison
├── results/
│   └── baselines/
│       ├── default/                                    # Per-record test predictions of the default baselines (pred, score)
│       └── tuned/                                      # Per-record test predictions of the tuned baselines (pred, score)
├── requirements.txt
└── LICENSE
```


## Dataset

The **Pregnancy Prediction Dataset (Version 1)** is publicly available on Kaggle under CC0:
https://www.kaggle.com/datasets/globaldataarchive/pregnancy-prediction-dataset/versions/1
(50,000 records, 40 input attributes, binary target `Pregnancy_Outcome`).

Data split: stratified 70 / 15 / 15 (train / validation / test) with seed 42. Preprocessing (median/mode imputation, category encoding and z-score standardization of non-binary numerical attributes) is fitted on the training split only.

## Installation

```bash
git clone https://github.com/divyamohan321/DF-SA-MRFO-SAINT-DeepFM-GF.git
cd DF-SA-MRFO-SAINT-DeepFM-GF
pip install -r requirements.txt
pip install --no-deps deepctr-torch==0.2.9 rtdl==0.0.13   # only needed for Baseline, Sensitivity_Calibration and Sensitivity_Analysis_Reduced_Attributes
```

Install the PyTorch build that matches your CUDA version (see the comment at the top of `requirements.txt`).

## How to run

The notebooks were written for **Google Colab** with the dataset on Google Drive.

1. Upload `Pregnancy_Prediction_Dataset.csv` to `MyDrive/` (or change `CSV_PATH` in each notebook).
2. Run `SAINT_DeepFM_DF_SA.ipynb` first. It writes `dfsa_mrfo_config.json` to `MyDrive/pregnancy_main_v3_fullfidelity/`. A copy of this file is in `configs/`.
3. Run `Optimizer_comparison.ipynb`. It writes `equal_budget_config.json` (copy in `configs/`).
4. `Optimization_Contribution.ipynb`, `Component_Contribution.ipynb`, `Fusion_Strategy_Analysis.ipynb` and `Five_Fold.ipynb` can then be run in any order.
5. `Baseline.ipynb` reads both config files (`MyDrive/pregnancy_main_v3_fullfidelity/dfsa_mrfo_config.json` and `MyDrive/equal_budget_config.json`). Run it before `Sensitivity_Calibration.ipynb`, which reuses its cache.
6. `Sensitivity_Analysis_Reduced_Attributes.ipynb` reads `MyDrive/dfsa_mrfo_config.json`.

To skip the search, copy the files from `configs/` to the Drive locations listed above.

Training seeds 42–47 are used for the multi-seed experiments. Results are cached as JSON files on Drive, so an interrupted run picks up from where it stopped.

## Hardware and software

| Experiment | Hardware |
|---|---|
| DF-SA-MRFO search, final model, Kernel SHAP, timing | NVIDIA RTX PRO 6000 Blackwell Server Edition (95 GB), CUDA 13.0, cuDNN 9.28.1 |
| Standard MRFO, optimization contribution, equal-budget optimizer comparison, baselines | NVIDIA A100-SXM4-40GB (Google Colab) |
| Five-fold cross-validation, reduced-attribute sensitivity analysis | NVIDIA Tesla T4 (Google Colab) |

Software: Python 3.13.16, PyTorch 2.14.1+cu130, NumPy 2.4.6, Pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, Matplotlib 3.10.0, Seaborn 0.13.2, XGBoost 3.0.3, LightGBM 4.6.0, CatBoost 1.2.8, Optuna 4.5.0, SHAP 0.54.1, pytorch-tabnet 4.1.0, rtdl 0.0.13, DeepCTR-Torch 0.2.9.

Results can differ slightly on different GPUs because GPU arithmetic is not fully deterministic across hardware.


## License

Code: MIT License (see `LICENSE`). The dataset is distributed by its owners under CC0 and is not part of this repository.

## Contact

Divya Mohan, divya.mohan22@outlook.com
