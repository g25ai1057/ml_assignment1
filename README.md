# MLOps Assignment 1 — House Price Prediction

Predicts house prices on the **Boston Housing** dataset using two classical ML models:
- `DecisionTreeRegressor` (branch: `dtree`)
- `KernelRidge` with RBF kernel (branch: `kernelridge`)

---

## Repository Structure

```
├── misc.py                        # Shared generic ML utility functions
├── train.py                       # DecisionTreeRegressor training script
├── train2.py                      # KernelRidge training script
├── requirements.txt               # Python dependencies
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions CI pipeline
└── README.md
```

---

## Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create and activate a Conda environment
```bash
conda create -n mlops_a1 python=3.10 -y
conda activate mlops_a1
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Running the Models

### DecisionTreeRegressor
```bash
python train.py
```

### KernelRidge
```bash
python train2.py
```

---

## CI/CD Pipeline

A GitHub Actions workflow (`.github/workflows/ci.yml`) is configured to trigger on every push to the `kernelridge` branch. It:
1. Checks out the code
2. Sets up Python 3.10
3. Installs all dependencies from `requirements.txt`
4. Runs `train.py` — displays DecisionTreeRegressor MSE
5. Runs `train2.py` — displays KernelRidge MSE

---

## Branches

| Branch        | Contents                                      |
|---------------|-----------------------------------------------|
| `main`        | README, misc.py, train.py, train2.py, CI      |
| `dtree`       | DecisionTreeRegressor (`train.py`)            |
| `kernelridge` | KernelRidge (`train2.py`) + GitHub Actions CI |

---

## Dataset

The Boston Housing dataset is loaded directly from the original CMU source as the scikit-learn built-in version was deprecated. See `misc.py → load_data()` for details.
