# DF-SA-MRFO-SAINT-DeepFM-GF

A hybrid tabular deep learning framework that combines **SAINT** and **DeepFM** through **adaptive gated feature fusion**, with hyperparameters optimized by **DF-SA-MRFO**, a diversity-feedback and success-adaptive variant of Manta Ray Foraging Optimization.

---

## Overview

- **SAINT branch:** learns contextual representations using feature-wise and inter-sample attention.
- **DeepFM branch:** models low-order and high-order feature interactions through linear, factorization-machine, and deep components.
- **Adaptive gated fusion:** combines the two representations with record-specific weights and a residual pathway.
- **DF-SA-MRFO:** a bio-inspired optimizer that regulates the chain, cyclone, and somersault foraging behaviors of manta rays using population diversity and recent search success.
- **Explainability:** Kernel SHAP analysis of feature contributions.

---

## Dataset

The experiments use the publicly available **Pregnancy Prediction Dataset** (Version 1, CC0 licence):

https://www.kaggle.com/datasets/globaldataarchive/pregnancy-prediction-dataset/versions/1

The dataset is not included in this repository. Download `Pregnancy_Prediction_Dataset.csv` and place it in the `data/` folder.

---

## Requirements

- Python 3.13
- PyTorch 2.14 (GPU recommended)
- NumPy, Pandas, SciPy, scikit-learn
- XGBoost, LightGBM, CatBoost
- pytorch-tabnet, rtdl, DeepCTR-Torch
- Optuna, SHAP
- Matplotlib, Seaborn

Install all dependencies with:

```bash
pip install -r requirements.txt
```

The experiments were run on Google Colab with an NVIDIA Tesla T4 GPU.

---


## Reproducibility

- Fixed random seeds are used for data partitioning, model training, optimization, and SHAP analysis.
- Preprocessing is fitted on the training data only and applied to the validation and test data.
- Small numerical differences may occur when running on different hardware or library versions.

---

## License

This project is released under the [MIT License](LICENSE).

---

## Contact
