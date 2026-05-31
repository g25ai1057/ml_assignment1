"""
train2.py - Train and evaluate a KernelRidge model on the Boston Housing dataset.
Uses the same generic helper functions from misc.py as train.py.
Branch: kernelridge
"""

from sklearn.kernel_ridge import KernelRidge
from misc import load_data, preprocess_data, train_model, evaluate_model, cross_validate_model, display_results


def main():
    print("\n[train2.py] KernelRidge — Boston Housing Dataset")

    # 1. Load data
    df = load_data()
    print(f"  Dataset loaded: {df.shape[0]} samples, {df.shape[1] - 1} features")

    # 2. Preprocess — KernelRidge benefits from feature scaling
    X_train, X_test, y_train, y_test, _ = preprocess_data(df, scale=True)

    # 3. Instantiate model
    model = KernelRidge(alpha=1.0, kernel='rbf', gamma=0.1)

    # 4. Cross-validation MSE (on training split, before final fit)
    cv_mse = cross_validate_model(model, X_train, y_train, cv=5)

    # 5. Train on full training set
    model = train_model(model, X_train, y_train)

    # 6. Evaluate on test set
    test_mse = evaluate_model(model, X_test, y_test)

    # 7. Display results
    display_results("KernelRidge (RBF)", test_mse, cv_mse)
    print(f"\nAverage MSE score on the test set: {test_mse:.4f}\n")


if __name__ == "__main__":
    main()
