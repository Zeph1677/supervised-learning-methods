import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def misclassification_error(y_true, y_pred):
    return np.mean(y_true != y_pred)


# Generate nonlinear noisy data exactly as specified
X, y = make_moons(n_samples=1000, noise=0.5, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=0
)

# Fully grown tree
full_tree = DecisionTreeClassifier(random_state=0)
full_tree.fit(X_train, y_train)

# Cost-complexity pruning path on training data
path = full_tree.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas

train_errors = []
test_errors = []
leaf_counts = []

for alpha in ccp_alphas:
    clf = DecisionTreeClassifier(random_state=0, ccp_alpha=alpha)
    clf.fit(X_train, y_train)

    y_train_pred = clf.predict(X_train)
    y_test_pred = clf.predict(X_test)

    train_errors.append(misclassification_error(y_train, y_train_pred))
    test_errors.append(misclassification_error(y_test, y_test_pred))
    leaf_counts.append(clf.get_n_leaves())

train_errors = np.array(train_errors)
test_errors = np.array(test_errors)
leaf_counts = np.array(leaf_counts)

# Basic summaries
best_idx = np.argmin(test_errors)
print("Question 4(e) summaries")
print("=" * 60)
print(f"Number of candidate alphas: {len(ccp_alphas)}")
print(f"Full tree leaves (alpha=0): {leaf_counts[0]}")
print(f"Full tree train error: {train_errors[0]:.4f}")
print(f"Full tree test error: {test_errors[0]:.4f}")
print("-")
print(f"Best test error alpha: {ccp_alphas[best_idx]:.8f}")
print(f"Best test error: {test_errors[best_idx]:.4f}")
print(f"Leaves at best alpha: {leaf_counts[best_idx]}")
print(f"Train error at best alpha: {train_errors[best_idx]:.4f}")
print("-")
print(f"Most pruned tree alpha: {ccp_alphas[-1]:.8f}")
print(f"Most pruned tree leaves: {leaf_counts[-1]}")
print(f"Most pruned train error: {train_errors[-1]:.4f}")
print(f"Most pruned test error: {test_errors[-1]:.4f}")

# Save data
np.savez(
    "Code/question4_data.npz",
    ccp_alphas=ccp_alphas,
    train_errors=train_errors,
    test_errors=test_errors,
    leaf_counts=leaf_counts,
    best_idx=best_idx,
)

# Plot 1: error vs alpha
plt.figure(figsize=(10, 6))
plt.plot(ccp_alphas, train_errors, marker="o", markersize=3, linewidth=1.5, label="Training Error")
plt.plot(ccp_alphas, test_errors, marker="s", markersize=3, linewidth=1.5, label="Test Error")
plt.scatter(
    ccp_alphas[best_idx],
    test_errors[best_idx],
    color="red",
    s=60,
    zorder=3,
    label=f"Best test error at alpha={ccp_alphas[best_idx]:.4f}",
)
plt.xscale("log")
plt.xlabel("ccp_alpha (log scale)")
plt.ylabel("Misclassification Error")
plt.title("Decision Tree Pruning Path: Training/Test Error vs ccp_alpha")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("Code/question4_error_vs_alpha.png", dpi=300)

# Plot 2: leaves vs alpha
plt.figure(figsize=(10, 6))
plt.plot(ccp_alphas, leaf_counts, marker="^", markersize=3, linewidth=1.5, color="purple")
plt.xscale("log")
plt.xlabel("ccp_alpha (log scale)")
plt.ylabel("Number of Leaves")
plt.title("Decision Tree Pruning Path: Number of Leaves vs ccp_alpha")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Code/question4_leaves_vs_alpha.png", dpi=300)

print("\nSaved:")
print("- Code/question4_data.npz")
print("- Code/question4_error_vs_alpha.png")
print("- Code/question4_leaves_vs_alpha.png")
