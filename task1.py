from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)
print("Train Accuracy:", train_acc)
print("Test Accuracy:", test_acc)

#StandardScaler is used to standardize the features by removing the mean and scaling to unit variance. 
#This can lead to data leakage if the scaler is fit on the entire dataset before splitting into training and testing sets.
#To avoid this, we should fit the scaler only on the training data and then transform both the training and testing data using the same scaler.