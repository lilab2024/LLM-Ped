"""使用项目的 CSV 划分训练并评估驾驶员让行随机森林模型。"""

import argparse

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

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


DEFAULT_N_ESTIMATORS = 600
DEFAULT_MAX_DEPTH = None
DEFAULT_MIN_SAMPLES_LEAF = 1
DEFAULT_MAX_FEATURES = 0.8
DEFAULT_SEED = 42


def build_model(
    feature_columns: pd.Index,
    *,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    max_depth: int | None = DEFAULT_MAX_DEPTH,
    min_samples_leaf: int = DEFAULT_MIN_SAMPLES_LEAF,
    max_features: str | float | None = DEFAULT_MAX_FEATURES,
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    categorical_columns = [column for column in CATEGORICAL_COLUMNS if column in feature_columns]
    numeric_columns = [column for column in feature_columns if column not in categorical_columns]
    # 每个原始类别特征编码为一列，保留每个类别特征的原始维数。
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])
    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=seed,
    )
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", classifier),
    ])


def evaluate(
    name: str, model: Pipeline, features: pd.DataFrame, labels: pd.Series
) -> dict[str, float]:
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    return evaluate_predictions(name, labels, predictions, probabilities)


def parse_max_depth(value: str) -> int | None:
    if value.lower() in {"none", "null", "unlimited"}:
        return None
    return int(value)


def main(argv: list[str] | None = None) -> dict[str, dict[str, float]]:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--n-estimators", type=int, default=DEFAULT_N_ESTIMATORS, help="树的数量")
    parser.add_argument("--max-depth", type=parse_max_depth, default=DEFAULT_MAX_DEPTH, help="树的最大深度；none 表示不限制")
    parser.add_argument(
        "--min-samples-leaf", type=int, default=DEFAULT_MIN_SAMPLES_LEAF, help="叶节点的最少样本数"
    )
    parser.add_argument("--max-features", type=float, default=DEFAULT_MAX_FEATURES, help="每棵树采样的特征比例")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子")
    add_feature_arguments(parser)
    args = parser.parse_args(argv)
    if args.n_estimators < 1 or args.min_samples_leaf < 1 or (args.max_depth is not None and args.max_depth < 1):
        parser.error("--n-estimators 和 --min-samples-leaf 至少为 1，--max-depth 必须为正整数或 none。")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed 必须在 [0, 2**32 - 1] 范围内。")

    (x_train, y_train), (x_val, y_val), (x_test, y_test), test_file_count = load_datasets(
        all_features=args.all_features
    )

    model = build_model(
        x_train.columns,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        max_features=args.max_features,
        seed=args.seed,
    )
    model.fit(x_train, y_train)
    dimensions = model.named_steps["classifier"].n_features_in_
    if dimensions != x_train.shape[1]:
        raise ValueError(f"分类器应接收 {x_train.shape[1]} 维输入，实际为 {dimensions} 维。")

    print(f"训练集 {len(y_train)} 条，分类器输入 {dimensions} 维，测试 CSV {test_file_count} 个。")
    print(
        f"随机森林参数 n_estimators={args.n_estimators}，max_depth={args.max_depth}，"
        f"min_samples_leaf={args.min_samples_leaf}，max_features={args.max_features:g}，seed={args.seed}。"
    )
    return {
        "validation": evaluate("验证集", model, x_val, y_val),
        "test": evaluate("测试集", model, x_test, y_test),
    }


if __name__ == "__main__":
    main()
