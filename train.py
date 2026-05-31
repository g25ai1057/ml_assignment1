"""
train.py - Train and evaluate a DecisionTreeRegressor on the Boston Housing dataset.
Uses generic helper functions from misc.py.
Branch: dtree
"""

from sklearn.tree import DecisionTreeRegressor
from misc import load_data, preprocess_data, train_model, evaluate_model, cross_validate_model, display_results


def main():
    print("\n[train.py] DecisionTreeRegressor — Boston Housing Dataset")

    # 1. Load data
    df = load_data()
    print(f"  Dataset loaded: {df.shape[0]} samples, {df.shape[1] - 1} features")

    # 2. Preprocess (Decision Trees don't require scaling, but we keep scale=False for clarity)
    X_train, X_test, y_train, y_test, _ = preprocess_data(df, scale=False)

    # 3. Instantiate model
    model = DecisionTreeRegressor(random_state=42)

    # 4. Cross-validation MSE (on training split, before final fit)
    cv_mse = cross_validate_model(model, X_train, y_train, cv=5)

    # 5. Train on full training set
    model = train_model(model, X_train, y_train)

    # 6. Evaluate on test set
    test_mse = evaluate_model(model, X_test, y_test)

    # 7. Display results
    display_results("DecisionTreeRegressor", test_mse, cv_mse)
    print(f"\nAverage MSE score on the test set: {test_mse:.4f}\n")


if __name__ == "__main__":
    main()
