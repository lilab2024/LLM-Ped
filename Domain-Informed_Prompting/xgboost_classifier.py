"""使用项目的 CSV 划分训练并评估驾驶员让行 XGBoost 二分类模型。"""

import argparse
from math import isfinite

import pandas as pd
from xgboost import XGBClassifier

if __package__:
    from .logistic_regression import (
        CATEGORICAL_COLUMNS,
        add_feature_arguments,
        evaluate_predictions,
        load_datasets,
    )
else:
    from logistic_regression import (
        CATEGORICAL_COLUMNS,
        add_feature_arguments,
        evaluate_predictions,
        load_datasets,
    )


def evaluate(
    name: str, model: XGBClassifier, features: pd.DataFrame, labels: pd.Series
) -> dict[str, float]:
    predictions = model.predict(features, iteration_range=(0, model.best_iteration + 1))
    probabilities = model.predict_proba(features, iteration_range=(0, model.best_iteration + 1))[:, 1]
    return evaluate_predictions(name, labels, predictions, probabilities)


def main(argv: list[str] | None = None) -> dict[str, dict[str, float]]:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--n-estimators", type=int, default=20, help="最大提升轮数")
    parser.add_argument("--learning-rate", type=float, default=0.1, help="学习率")
    parser.add_argument("--max-depth", type=int, default=1, help="树的最大深度")
    parser.add_argument(
        "--min-child-weight", type=float, default=1.0, help="子节点所需的最小二阶梯度和"
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    add_feature_arguments(parser)
    args = parser.parse_args(argv)
    if args.n_estimators < 1 or args.max_depth < 1:
        parser.error("--n-estimators 和 --max-depth 至少为 1。")
    if not isfinite(args.learning_rate) or not 0 < args.learning_rate <= 1:
        parser.error("--learning-rate 必须在 (0, 1] 范围内。")
    if not isfinite(args.min_child_weight) or args.min_child_weight < 0:
        parser.error("--min-child-weight 必须是有限的非负数。")

    (x_train, y_train), (x_val, y_val), (x_test, y_test), test_file_count = load_datasets(
        all_features=args.all_features
    )

    # 训练集决定类别编码，验证集和测试集的未知类别按缺失值处理。
    for column in CATEGORICAL_COLUMNS:
        if column not in x_train.columns:
            continue
        x_train[column] = x_train[column].astype("category")
        dtype = x_train[column].dtype
        x_val[column] = x_val[column].astype(dtype)
        x_test[column] = x_test[column].astype(dtype)

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        enable_categorical=True,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        min_child_weight=args.min_child_weight,
        subsample=0.8,
        colsample_bytree=0.9,
        early_stopping_rounds=30,
        random_state=args.seed,
        n_jobs=1,
    )
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    if model.n_features_in_ != x_train.shape[1]:
        raise ValueError(
            f"分类器应接收 {x_train.shape[1]} 维输入，实际为 {model.n_features_in_} 维。"
        )

    print(
        f"训练集 {len(y_train)} 条，分类器输入 {model.n_features_in_} 维，"
        f"测试 CSV {test_file_count} 个。"
    )
    print(
        f"XGBoost 随机种子 {args.seed}，最佳提升轮数 {model.best_iteration + 1}，"
        f"上限 {args.n_estimators}。"
    )
    return {
        "validation": evaluate("验证集", model, x_val, y_val),
        "test": evaluate("测试集", model, x_test, y_test),
    }


if __name__ == "__main__":
    main()
