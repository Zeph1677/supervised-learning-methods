from io import StringIO
from pathlib import Path

import pandas as pd
from scipy.io import arff
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


def load_dataset(base_dir: Path) -> pd.DataFrame:
    csv_file = base_dir / "Q4_data.csv"
    arff_file = base_dir / "Q4_data.arff"

    if csv_file.exists():
        return pd.read_csv(csv_file)

    with open(arff_file, "rb") as response:
        raw_chunks = []
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            raw_chunks.append(chunk)

    raw_data = b"".join(raw_chunks)
    dataset, _ = arff.loadarff(StringIO(raw_data.decode("utf-8")))
    return pd.DataFrame(dataset)


def save_confusion_matrix(path: Path, y_true, y_pred) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    )
    matrix_df.to_csv(path)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    output_dir = base_dir / "q4_outputs"
    output_dir.mkdir(exist_ok=True)

    data = load_dataset(base_dir)
    data["Class"] = data["Class"].apply(
        lambda value: int(value.decode("utf-8")) if isinstance(value, bytes) else int(value)
    )

    X = data.drop(columns=["Class"])
    y = data["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    models = {
        "LR": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "kNN": KNeighborsClassifier(n_neighbors=5),
        "RF": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42
        ),
        "GBC": GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    for name, model in models.items():
        if name == "GBC":
            model.fit(X_train_scaled, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train_scaled, y_train)

        train_pred = model.predict(X_train_scaled)
        test_pred = model.predict(X_test_scaled)

        save_confusion_matrix(output_dir / f"{name}_confusion_train.csv", y_train, train_pred)
        save_confusion_matrix(output_dir / f"{name}_confusion_test.csv", y_test, test_pred)

    print(f"Saved confusion matrices to {output_dir}")


if __name__ == "__main__":
    main()