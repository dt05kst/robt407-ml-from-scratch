# Machine Learning from Scratch with NumPy

Course project for **ROBT 407 Machine Learning with Applications**, Nazarbayev University, Fall 2026 (team of 2).

Core learning algorithms, validation routines and metrics are implemented from scratch in NumPy/SciPy in a shared toolkit (`mlcore.py`). They are then studied in five experiment notebooks. scikit-learn is used only to load datasets and in cells clearly marked as library comparisons.

## What is implemented

`mlcore.py` (about 300 lines) contains:

- **Classification:** Pocket PLA, logistic regression (loss, gradient, Hessian; L-BFGS and other optimizers)
- **Regression:** least squares, gradient descent, several linear solvers, ridge (L2) and lasso (L1 via ISTA)
- **Features and preprocessing:** bias term, polynomial and Legendre features, train-fitted standardization
- **Validation:** k-fold and stratified splits, closed-form leave-one-out CV for ridge
- **Metrics:** accuracy, precision, recall, F1, confusion matrix, ROC curve and AUC, MSE, R²
- **Theory checks:** numerical gradient checking, Hoeffding bound, exact out-of-sample error for Legendre targets

## Notebooks

| Notebook | Topic | Data |
| --- | --- | --- |
| `Part1_Pocket_PLA.ipynb` | Pocket PLA, label noise, initialization | Synthetic, handwritten digits 1 vs 5 |
| `Part2_Linear_Regression.ipynb` | Five solvers, ill-conditioning, learning curves, benchmarking | California housing |
| `Part3_Logistic_Regression.ipynb` | Theory and optimizers, separable case | Breast cancer |
| `Part4_Regularization.ipynb` | Overfitting heatmaps, L1/L2, sparsity, LOOCV, data snooping | Synthetic |
| `Part5_Digits_Challenge.ipynb` | Digit classification with strict 10-fold CV, weight maps, error gallery | MNIST |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Run each notebook top to bottom. Set `FAST = True` at the top of a notebook for a quick run; `FAST = False` reproduces the full experiments (slower). All randomness is seeded with `np.random.default_rng(407)`. California housing and MNIST are downloaded on first use.

## Methodology notes

- Test labels are never used for tuning; scaling and feature selection are fitted on training data only.
- Pocket PLA with L1/L2 in Part 5 uses a regularized ranking of PLA iterates. It is a heuristic, not a penalized optimizer.
