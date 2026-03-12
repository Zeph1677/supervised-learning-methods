import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier


SEED = 0
TRAIN_SIZE = 500
TEST_SIZE = 10_000
MAX_K = 200


def generate_data(n: int):
    x = np.random.uniform(-3, 3, (n, 2))
    r = np.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2)
    y = (r > 1.5).astype(int)
    noise_idx = np.random.choice(n, int(0.2 * n), replace=False)
    y[noise_idx] = 1 - y[noise_idx]
    return x, y

def main():
    np.random.seed(SEED)

    x_train, y_train = generate_data(TRAIN_SIZE)
    x_test, y_test = generate_data(TEST_SIZE)

    ks = np.arange(1, MAX_K + 1)
    test_errors = []
    cv_errors = []

    for k in ks:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(x_train, y_train)

        test_error = np.mean(model.predict(x_test) != y_test)
        cv_accuracy = cross_val_score(
            model,
            x_train,
            y_train,
            cv=5,
            scoring="accuracy",
            n_jobs=-1,
        ).mean()

        test_errors.append(test_error)
        cv_errors.append(1 - cv_accuracy)

    test_errors = np.array(test_errors)
    cv_errors = np.array(cv_errors)

    output_dir = Path(__file__).resolve().parent / "SubmitFile"
    results_dir = output_dir / "results"
    figures_dir = output_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    results_path = results_dir / "task2_knn_results.csv"
    figure_path = figures_dir / "task2_knn_cv_vs_test.pdf"

    data = np.column_stack((ks, test_errors, cv_errors))
    np.savetxt(
        results_path,
        data,
        delimiter=",",
        header="k,test_error,cv_error",
        comments="",
        fmt=["%d", "%.6f", "%.6f"],
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, test_errors, label="True test error", linewidth=2)
    ax.plot(ks, cv_errors, label="5-fold CV estimate", linewidth=2)
    ax.set_xlabel("k")
    ax.set_ylabel("Misclassification error")
    ax.set_title("Task 2: k-NN test error and 5-fold CV estimate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_path)
    plt.close(fig)

    best_test_idx = int(np.argmin(test_errors))
    best_cv_idx = int(np.argmin(cv_errors))

    print(f"Saved results to {results_path}")
    print(f"Saved figure to {figure_path}")
    print(
        "Best test error: "
        f"k={ks[best_test_idx]}, error={test_errors[best_test_idx]:.4f}"
    )
    print(
        "Best CV error: "
        f"k={ks[best_cv_idx]}, error={cv_errors[best_cv_idx]:.4f}"
    )


if __name__ == "__main__":
    main()
