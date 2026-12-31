

import argparse
import json
import re
from math import isfinite
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.utils import resample


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
EXCLUDED_COLUMNS = {
    "Location ID",
    "Time Started Crossing",
    "Vehicle Speed",
    "Opposite Direction Yield",
    "Pedestrian Destination",
}
TARGET_COLUMN = "target"
EXPECTED_FEATURE_COUNT = 28
ALL_FEATURE_COUNT = 33
VALIDATION_SEED = 42
VALIDATION_FRACTION = 0.2
DEFAULT_C = 1.0
DEFAULT_SEED = 42
TEXT_COLUMNS = [
    "Pedestrian Origin",
    "Pedestrian Destination",
    "Pedestrian Type",
    "Markings",
]
CATEGORICAL_COLUMNS = [*TEXT_COLUMNS, "Posted Speed"]
# 缩放量级最大的数值列，改善 Newton-CG 的收敛性。
SCALED_COLUMNS = ["Time Showed Intent", "Time Started Crossing", "Minor AADT", "Major AADT"]


def add_feature_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--all-features", action=argparse.BooleanOptionalAction, default=True,
        help="使用全部 33 个非标签变量（默认）；--no-all-features 切换到旧的 28 变量模式。",
    )


def load_split(paths: list[Path], *, all_features: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    if not paths:
        raise FileNotFoundError("未找到数据集的 CSV 文件。")

    frames = []
    excluded_columns = set() if all_features else EXCLUDED_COLUMNS
    for path in paths:
        frame = pd.read_csv(path, usecols=lambda column: column not in excluded_columns)
        if frame.columns[-1] != TARGET_COLUMN:
            raise ValueError(f"{path.name} 的最后一列应为 {TARGET_COLUMN}。")
        if frames and not frame.columns.equals(frames[0].columns):
            raise ValueError(f"{path.name} 的列名或顺序与 {paths[0].name} 不一致。")
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    labels = data.iloc[:, -1]
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{paths[0].name} 所属数据集的标签必须为 0 或 1。")

    features = data.drop(columns=TARGET_COLUMN)
    expected_count = ALL_FEATURE_COUNT if all_features else EXPECTED_FEATURE_COUNT
    if features.shape[1] != expected_count:
        raise ValueError(f"预期 {expected_count} 个输入变量，实际有 {features.shape[1]} 个。")

    for column in TEXT_COLUMNS:
        if column in features.columns:
            features[column] = features[column].str.strip()
    return features, labels.astype(int)



def load_json_test(paths: list[Path], *, all_features: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Parse the narrative test4.0 JSON for legacy experiments."""
    type_codes = {
        "person on foot": "A", "person on bike": "B", "person on vehicle": "C",
        "person walking bike": "D", "mixed types": "E", "other": "F",
        "person with a dog": "G", "person with a stroller or small child": "H",
    }
    opposite_codes = {
        "absent": 0, "opposite direction vehicle yields": 1,
        "opposite direction vehicle does not yield": 2,
    }
    simple_maps = {
        "Bike Lane(s)": {"bike lanes absent": 0, "bike lanes present": 1},
        "Weather": {"no precipitation": 0, "rain": 1, "snow": 2},
        "Signage": {"no signage": 0, "signed crosswalk": 1},
        "Markings": {"unmarked": "U", "continental": "C", "standard": "S"},
        "Presence of Single Family": {"absent": 0, "present": 1},
        "Presence of Apartments": {"absent": 0, "present": 1},
        "Presence of Commercial": {"absent": 0, "present": 1},
        "Presence of Gas Station/Convenient Store": {"absent": 0, "present": 1},
        "Presence of Restaurants/Bars": {"absent": 0, "present": 1},
        "Presence of Parking Lots": {"absent": 0, "present": 1},
        "Presence of on street parking": {"none": 0, "one-sided": 1, "two-sided": 2},
        "Tree Cover": {"no tree cover": 0, "very low tree cover": 1, "low tree cover": 2,
                       "moderate tree cover": 3, "high tree cover": 4},
        "lighting": {"no lighting": 0, "lighting present": 1},
        "road surface": {"dry": 0, "wet": 1},
    }
    field_specs = [
        ("Time Showed Intent", r"intention to cross at ([\d.]+) \(HHMMSS\)", "int"),
        ("Number of Pedestrians", r"Pedestrian group size: ([^\n]+)", "int"),
        ("Pedestrian Origin", r"Pedestrian origin corner: ([^\n]+)", "text"),
        ("Pedestrian Destination", r"Pedestrian destination corner: ([^\n]+)", "text"),
        ("Pedestrian Type", r"Pedestrian type: ([^\n]+)", "type"),
        ("Vehicle Speed", r"Approaching vehicle speed: ([\d.]+) mph", "float"),
        ("Opposite Direction Yield", r"Opposite-direction vehicle yield condition: ([^\n]+)", "opposite"),
        ("Following Vehicle", r"Presence of a following vehicle: ([^\n]+)", "following"),
        ("Posted Speed", r"Posted speed limit: ([\d.]+) mph", "int"),
        ("Number Lanes Main", r"Number of lanes on the major road: ([\d.]+)", "int"),
        ("Crossing Width (Major)", r"Total pedestrian crossing width: ([\d.]+) feet", "float"),
        ("Bike Lane(s)", r"Bike lanes: ([^\n]+)", "map"),
        ("Weather", r"Weather: ([^\n]+)", "map"),
        ("Signage", r"Crosswalk signage: ([^\n]+)", "map"),
        ("Markings", r"Crosswalk markings: ([^\n]+)", "map"),
        ("Presence of Single Family", r"Single-family residences present: ([^\n]+)", "map"),
        ("Presence of Apartments", r"Apartments present: ([^\n]+)", "map"),
        ("Presence of Commercial", r"Commercial areas present: ([^\n]+)", "map"),
        ("Presence of Gas Station/Convenient Store", r"Gas stations or convenience stores present: ([^\n]+)", "map"),
        ("Presence of Restaurants/Bars", r"Restaurants or bars present: ([^\n]+)", "map"),
        ("Presence of Parking Lots", r"Parking lots present: ([^\n]+)", "map"),
        ("Dist to Nearest Park", r"Distance to nearest park: ([\d.]+) miles", "float"),
        ("Dist to Nearest School", r"Distance to nearest school: ([\d.]+) miles", "float"),
        ("Presence of on street parking", r"On-street parking present: ([^\n]+)", "map"),
        ("PAWS Score", r"PAWS score\(walkability score\): ([\d.]+)", "float"),
        ("Tree Cover", r"Tree cover: ([^\n]+)", "map"),
        ("lighting", r"Street lighting: ([^\n]+)", "map"),
        ("road surface", r"Road surface condition: ([^\n]+)", "map"),
        ("Number of bus stops", r"Number of bus stops within one block: ([\d.]+)", "int"),
        ("Minor AADT", r"Minor road Annual Average Daily Traffic\s*:\s*([^\n]+)", "nullable_float"),
        ("Major AADT", r"Major road Annual Average Daily Traffic\s*:\s*([^\n]+)", "nullable_float"),
    ]
    if not all_features:
        field_specs = [spec for spec in field_specs if spec[0] not in EXCLUDED_COLUMNS]
    records, targets = [], []
    for path in paths:
        samples = json.loads(path.read_text(encoding="utf-8"))
        for sample in samples:
            text = sample["input"]
            row = {"Location ID": int(sample["Location ID"])} if all_features else {}
            for column, pattern, kind in field_specs:
                match = re.search(pattern, text, flags=re.IGNORECASE)
                if not match:
                    raise ValueError(f"{path.name}: 缺少 {column} 字段。")
                value = match.group(1).strip().rstrip(".")
                if kind == "int":
                    row[column] = int(float(value))
                elif kind == "float":
                    row[column] = float(value)
                elif kind == "nullable_float":
                    row[column] = float(value) if value.lower() != "nan" else float("nan")
                elif kind == "text":
                    row[column] = value
                elif kind == "type":
                    try:
                        row[column] = type_codes[value.lower()]
                    except KeyError as error:
                        raise ValueError(f"未知行人类型：{value}") from error
                elif kind == "opposite":
                    try:
                        row[column] = opposite_codes[value.lower()]
                    except KeyError as error:
                        raise ValueError(f"未知对向车辆让行状态：{value}") from error
                elif kind == "following":
                    normalized = value.lower()
                    if normalized not in {"absent", "following vehicle exists"}:
                        raise ValueError(f"未知后车状态：{value}")
                    row[column] = int(normalized != "absent")
                else:
                    try:
                        row[column] = simple_maps[column][value.lower()]
                    except KeyError as error:
                        raise ValueError(f"{column} 出现未知值：{value}") from error
                if all_features and column == "Time Showed Intent":
                    # train-noval.csv retains this column, but test4.0 intentionally omits it.
                    row["Time Started Crossing"] = float("nan")
            target_match = re.search(r"The answer is:\s*([01])\b", sample["output"])
            if not target_match:
                raise ValueError(f"{path.name}: 无法解析标签。")
            records.append(row)
            targets.append(int(target_match.group(1)))

    frame = pd.DataFrame(records)
    expected_count = ALL_FEATURE_COUNT if all_features else EXPECTED_FEATURE_COUNT
    if frame.shape[1] != expected_count:
        raise ValueError(f"测试集预期 {expected_count} 个输入变量，实际有 {frame.shape[1]} 个。")
    return frame, pd.Series(targets, name=TARGET_COLUMN, dtype="int")


def load_datasets(*, all_features: bool = True) -> tuple[
    tuple[pd.DataFrame, pd.Series],
    tuple[pd.DataFrame, pd.Series],
    tuple[pd.DataFrame, pd.Series],
    int,
]:
    train_path = DATA_DIR / "train-noval.csv"
    validation_path = DATA_DIR / "validation_story.csv"
    legacy_train_path = DATA_DIR / "train.csv"
    if not all_features and not train_path.is_file() and legacy_train_path.is_file() and validation_path.is_file():
        train_path = legacy_train_path

    if all_features or train_path.is_file():
        x_train, y_train = load_split([train_path], all_features=all_features)
        x_val, y_val = load_split([validation_path], all_features=all_features)
    else:
        features, labels = load_split([DATA_DIR / "train_story.csv"], all_features=all_features)
        # 固定划分，让不同模型和模型种子共用同一套训练/验证数据。
        x_train, x_val, y_train, y_val = train_test_split(
            features, labels, test_size=VALIDATION_FRACTION, stratify=labels,
            random_state=VALIDATION_SEED,
        )

    # 原始 CSV 保留了 test4.0 JSON 省略的 Time Started Crossing。
    test_dir = DATA_DIR / "split_by_location_opposite"
    test_pattern = "location_*.csv"
    test_paths = sorted(test_dir.glob(test_pattern), key=lambda path: int(path.stem.split("_")[-1]))
    if not test_paths:
        raise FileNotFoundError(f"{test_dir} 中没有 {test_pattern} 测试文件。")
    x_test, y_test = load_split(test_paths, all_features=all_features)
    for features in (x_val, x_test):
        if not features.columns.equals(x_train.columns):
            raise ValueError("训练集、验证集和测试集的输入列名或顺序不一致。")
    if y_train.nunique() != 2:
        raise ValueError("训练集必须同时包含标签 0 和 1。")

    return (x_train, y_train), (x_val, y_val), (x_test, y_test), len(test_paths)


def bootstrap_training_rows(
    features: pd.DataFrame, labels: pd.Series, *, seed: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Draw one stratified bootstrap sample with the original training size."""
    sampled_features, sampled_labels = resample(
        features, labels, replace=True, n_samples=len(labels), stratify=labels, random_state=seed
    )
    print(f"训练集分层自助抽样 {len(sampled_labels)} 条，来自 {sampled_labels.index.nunique()} 条原始记录。")
    return sampled_features.reset_index(drop=True), sampled_labels.reset_index(drop=True)


def build_model(
    feature_columns: pd.Index, *, c: float = DEFAULT_C, seed: int = DEFAULT_SEED
) -> Pipeline:
    categorical_columns = [column for column in CATEGORICAL_COLUMNS if column in feature_columns]
    unscaled_columns = [
        column for column in feature_columns
        if column not in CATEGORICAL_COLUMNS and column not in SCALED_COLUMNS
    ]
    scaled_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), unscaled_columns),
        ("scaled", scaled_pipeline, [column for column in SCALED_COLUMNS if column in feature_columns]),
        ("categorical", categorical_pipeline, categorical_columns),
    ])
    classifier = LogisticRegression(
        solver="newton-cg", C=c, max_iter=20000, fit_intercept=True, random_state=seed
    )
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", classifier),
    ])


def evaluate_predictions(name: str, labels: pd.Series, predictions, probabilities) -> dict[str, float]:
    scores = {
        "Accuracy": accuracy_score(labels, predictions),
        "Precision": precision_score(labels, predictions, zero_division=0),
        "Recall": recall_score(labels, predictions, zero_division=0),
        "F1": f1_score(labels, predictions, zero_division=0),
    }
    if labels.nunique() == 2:
        scores["ROC-AUC"] = roc_auc_score(labels, probabilities)
    print(f"\n{name}（{len(labels)} 条）")
    for metric, score in scores.items():
        print(f"{metric:<9} {score:.4f}")
    return scores


def evaluate(
    name: str, model: Pipeline, features: pd.DataFrame, labels: pd.Series
) -> dict[str, float]:
    predictions = model.predict(features)
    scores = evaluate_predictions(name, labels, predictions, model.predict_proba(features)[:, 1])
    print("混淆矩阵（行是真实标签，列是预测标签，顺序为 0、1）")
    print(confusion_matrix(labels, predictions, labels=[0, 1]))
    return scores


def main(argv: list[str] | None = None) -> dict[str, dict[str, float]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--c",
        type=float,
        default=DEFAULT_C,
        help=f"L2 正则化强度的倒数，默认 {DEFAULT_C:g}",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子")
    add_feature_arguments(parser)
    parser.add_argument("--bootstrap-train", action="store_true", help="对训练集按类别有放回抽样")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("--seed 必须在 [0, 2**32 - 1] 范围内。")
    if not isfinite(args.c) or args.c <= 0:
        parser.error("--c 必须是有限的正数。")

    (x_train, y_train), (x_validation, y_validation), (x_test, y_test), test_file_count = load_datasets(
        all_features=args.all_features
    )
    if args.bootstrap_train:
        x_train, y_train = bootstrap_training_rows(x_train, y_train, seed=args.seed)

    model = build_model(x_train.columns, c=args.c, seed=args.seed)
    model.fit(x_train, y_train)
    classifier = model.named_steps["classifier"]
    dimensions = classifier.n_features_in_
    if dimensions != x_train.shape[1]:
        raise ValueError(f"分类器应接收 {x_train.shape[1]} 维输入，实际为 {dimensions} 维。")
    print(
        f"逻辑回归参数 C={classifier.C:g}，solver={classifier.solver}，"
        f"max_iter={classifier.max_iter}，seed={args.seed}。"
    )
    print(f"训练集 {len(y_train)} 条，分类器输入 {dimensions} 维，测试 CSV {test_file_count} 个。")
    return {
        "validation": evaluate("验证集", model, x_validation, y_validation),
        "test": evaluate("测试集", model, x_test, y_test),
    }


if __name__ == "__main__":
    main()
