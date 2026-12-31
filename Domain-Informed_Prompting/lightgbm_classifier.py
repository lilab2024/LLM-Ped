"""使用项目的 CSV 划分训练并评估驾驶员让行模型（LightGBM 4.7+）。"""

import argparse
from math import isfinite

import pandas as pd
from lightgbm import LGBMClassifier, early_stopping

if __package__:
    from .logistic_regression import (
        CATEGORICAL_COLUMNS,
        add_feature_arguments,
        bootstrap_training_rows,
        evaluate_predictions,
        load_datasets,
    )
else:
    from logistic_regression import (
        CATEGORICAL_COLUMNS,
        add_feature_arguments,
        bootstrap_training_rows,
        evaluate_predictions,
        load_datasets,
    )


def evaluate(
    name: str, model: LGBMClassifier, features: pd.DataFrame, labels: pd.Series
) -> dict[str, float]:
    predictions = model.predict(features, num_iteration=model.best_iteration_)
    probabilities = model.predict_proba(features, num_iteration=model.best_iteration_)[:, 1]
    return evaluate_predictions(name, labels, predictions, probabilities)


def main(argv: list[str] | None = None) -> dict[str, dict[str, float]]:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--n-estimators", type=int, default=20, help="最大提升轮数")
    parser.add_argument("--learning-rate", type=float, default=0.05, help="学习率")
    parser.add_argument("--num-leaves", type=int, default=3, help="单棵树的最大叶节点数")
    parser.add_argument("--min-child-samples", type=int, default=60, help="叶节点的最小样本数")
    parser.add_argument("--subsample", type=float, default=0.8, help="每轮训练使用的样本比例")
    parser.add_argument("--subsample-freq", type=int, default=1, help="行采样间隔；0 表示关闭行采样")
    parser.add_argument("--colsample-bytree", type=float, default=0.9, help="每棵树使用的特征比例")
    parser.add_argument("--seed", type=int, default=42, help="LightGBM 的随机种子")
    add_feature_arguments(parser)
    parser.add_argument("--bootstrap-train", action="store_true", help="对训练集按类别有放回抽样")
    args = parser.parse_args(argv)
    if args.n_estimators < 1 or args.min_child_samples < 1 or args.num_leaves < 2:
        parser.error("--n-estimators 和 --min-child-samples 至少为 1，--num-leaves 至少为 2。")
    if not isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate 必须是有限的正数。")

    (x_train, y_train), (x_val, y_val), (x_test, y_test), test_file_count = load_datasets(
        all_features=args.all_features
    )
    if args.bootstrap_train:
        x_train, y_train = bootstrap_training_rows(x_train, y_train, seed=args.seed)

    # 只从训练集确定类别。验证集和测试集里的新类别按缺失值处理。
    categorical_columns = [column for column in CATEGORICAL_COLUMNS if column in x_train.columns]
    for column in categorical_columns:
        x_train[column] = x_train[column].astype("category")
        x_val[column] = x_val[column].astype(x_train[column].dtype)
        x_test[column] = x_test[column].astype(x_train[column].dtype)

    model = LGBMClassifier(
        objective="binary",
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        min_child_samples=args.min_child_samples,
        subsample=args.subsample,
        subsample_freq=args.subsample_freq,
        colsample_bytree=args.colsample_bytree,
        reg_lambda=1.0,
        random_state=args.seed,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(
        x_train,
        y_train,
        categorical_feature=categorical_columns,
        eval_X=x_val,
        eval_y=y_val,
        eval_metric="binary_logloss",
        callbacks=[early_stopping(stopping_rounds=30, verbose=False)],
    )
    if model.n_features_in_ != x_train.shape[1]:
        raise ValueError(
            f"分类器应接收 {x_train.shape[1]} 维输入，实际为 {model.n_features_in_} 维。"
        )

    print(
        f"训练集 {len(y_train)} 条，分类器输入 {model.n_features_in_} 维，"
        f"测试 CSV {test_file_count} 个。"
    )
    print(
        f"LightGBM 随机种子 {args.seed}，最佳提升轮数 {model.best_iteration_}，"
        f"上限 {args.n_estimators}。"
    )
    return {
        "validation": evaluate("验证集", model, x_val, y_val),
        "test": evaluate("测试集", model, x_test, y_test),
    }


if __name__ == "__main__":
    main()
