import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

# Generate data function from assignment
def generate_data(n):
    X = np.random.uniform(-3, 3, (n, 2))
    # True nonlinear boundary (circle)
    r = np.sqrt(X[:, 0]**2 + X[:, 1]**2)
    y = (r > 1.5).astype(int)
    # Add strong label noise (20%)
    noise_idx = np.random.choice(n, int(0.2 * n), replace=False)
    y[noise_idx] = 1 - y[noise_idx]
    return X, y

# Set random seed for reproducibility
np.random.seed(0)

# Generate training and test data
print("Generating training data (n=500)...")
X_train, y_train = generate_data(500)

print("Generating test data (m=10,000)...")
X_test, y_test = generate_data(10000)

# (a) Numerically estimate TestErr(k) for k = 1,...,200
print("\nComputing Test Error for k=1 to 200...")
k_values = np.arange(1, 201)
test_errors = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    test_err = np.mean(y_pred != y_test)
    test_errors.append(test_err)
    if (k-1) % 50 == 0:
        print(f"  k={k}: TestErr={test_err:.4f}")

test_errors = np.array(test_errors)
print(f"  k=200: TestErr={test_errors[-1]:.4f}")

# (b) Computing 5-fold CV error
print("\nComputing 5-fold Cross-Validation Error for k=1 to 200...")
cv_errors = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    # cross_val_score returns accuracy, so we need to convert to error
    cv_scores = cross_val_score(knn, X_train, y_train, cv=5, scoring='accuracy')
    cv_err = 1 - cv_scores.mean()
    cv_errors.append(cv_err)
    if (k-1) % 50 == 0:
        print(f"  k={k}: CV_Error={cv_err:.4f}")

cv_errors = np.array(cv_errors)
print(f"  k=200: CV_Error={cv_errors[-1]:.4f}")

# Save data to file for later plotting
print("\nSaving data...")
np.savez('e:\\vscode\\STAT3006-A1\\question2_data.npz', 
         k_values=k_values, 
         test_errors=test_errors, 
         cv_errors=cv_errors)

# (d) Analysis - Compare CV to Test Error
print("\n" + "="*60)
print("ANALYSIS: CV vs Test Error")
print("="*60)

# Find optimal k based on test error
optimal_k_test = np.argmin(test_errors) + 1
min_test_err = test_errors[optimal_k_test - 1]
print(f"\nBased on Test Error:")
print(f"  Optimal k: {optimal_k_test}")
print(f"  Minimum Test Error: {min_test_err:.4f}")

# Find optimal k based on CV error
optimal_k_cv = np.argmin(cv_errors) + 1
min_cv_err = cv_errors[optimal_k_cv - 1]
print(f"\nBased on CV Error:")
print(f"  Optimal k: {optimal_k_cv}")
print(f"  Minimum CV Error: {min_cv_err:.4f}")

# Compare CV and Test errors at various k values
print(f"\nComparison at different k values:")
print(f"{'k':<5} {'Test Error':<15} {'CV Error':<15} {'Difference':<15}")
print("-" * 50)
for k in [1, 5, 10, 20, 50, 100, 150, 200]:
    test_err = test_errors[k-1]
    cv_err = cv_errors[k-1]
    diff = cv_err - test_err
    print(f"{k:<5} {test_err:<15.4f} {cv_err:<15.4f} {diff:<15.4f}")

# Calculate correlation between CV and Test errors
correlation = np.corrcoef(test_errors, cv_errors)[0, 1]
print(f"\nCorrelation between CV and Test Errors: {correlation:.4f}")

# (e) Comment on the performance
print("\n" + "="*60)
print("OBSERVATION: k-NN Performance")
print("="*60)
print(f"\n1. Bias-Variance Tradeoff:")
print(f"   - Small k (k=1-10): Low bias, high variance")
print(f"     Test Error[k=1]: {test_errors[0]:.4f}")
print(f"   - Large k (k>100): High bias, low variance")
print(f"     Test Error[k=200]: {test_errors[199]:.4f}")
print(f"   - Optimal around k={optimal_k_test} with error {min_test_err:.4f}")

print(f"\n2. CV Estimate Quality:")
print(f"   - CV tracks test error reasonably well (correlation: {correlation:.4f})")
print(f"   - CV tends to slightly {'overestimate' if np.mean(cv_errors) > np.mean(test_errors) else 'underestimate'} test error")
print(f"   - Suggests CV is useful for model selection")

print(f"\n3. Data Characteristics:")
print(f"   - Highly nonlinear decision boundary (circular)")
print(f"   - 20% label noise")
print(f"   - Optimal k suggests preference for local structure capture")

print("\nAll computations completed successfully!")
