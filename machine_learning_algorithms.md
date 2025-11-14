
# Machine Learning Algorithms – Full Explanation & Code Examples

This document provides clear explanations and complete Python code for the most commonly used **Machine Learning algorithms**.  
Algorithms are grouped into categories for easier understanding.

---

# 📌 Table of Contents
1. Supervised Learning  
   - Linear Regression  
   - Logistic Regression  
   - Decision Tree Classifier  
   - Decision Tree Regressor  
   - Support Vector Machine (SVM)  
   - Naïve Bayes (GaussianNB)  
   - KNN Classifier (from scratch)
2. Unsupervised Learning  
   - K-Means Clustering  
   - Hierarchical Clustering  
3. Ensemble Learning  
   - Random Forest Classifier  
   - Random Forest Regressor  
   - AdaBoost Classifier  
4. Dimensionality Reduction  
   - PCA (Principal Component Analysis)
5. Neural Networks  
   - MLPClassifier  
6. Regression Variants  
   - Ridge Regression  
7. Extras  
   - Linear Regression (from scratch)  
   - Sigmoid Function  

---

# 🧠 1. Linear Regression
### ✔️ Used for predicting continuous numeric values.

### **Example Problem**
Predict the price of a house based on area.

### **Code**
```python
from sklearn.linear_model import LinearRegression
import numpy as np

X = np.array([[800], [1000], [1200], [1500], [1800]])  # features
y = np.array([10, 12, 14, 18, 20])  # target values

model = LinearRegression()
model.fit(X, y)

print("Prediction for 1600 sq ft:", model.predict([[1600]])[0])
```

### **Explanation**
- Model learns a line of best fit: **y = mx + c**
- `fit()` trains the model  
- `predict()` gives results for unseen data

---

# 🧠 2. Logistic Regression
### ✔️ Used for binary classification.

### **Example Problem**
Will a student pass based on study hours?

### **Code**
```python
from sklearn.linear_model import LogisticRegression
import numpy as np

X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([0, 0, 0, 1, 1, 1])

model = LogisticRegression()
model.fit(X, y)

print("Pass prediction for 5 hours:", model.predict([[5]])[0])
```

### **Explanation**
- Uses **sigmoid function** → outputs probability  
- If probability > 0.5 → class 1 (pass)

---

# 🌳 3. Decision Tree Classifier
### ✔️ Used to classify using tree-like structure.

```python
from sklearn.tree import DecisionTreeClassifier

X = [[30, 70], [25, 80], [35, 60], [40, 90]]  # temp, humidity
y = ["Yes", "Yes", "No", "No"]  # play cricket?

model = DecisionTreeClassifier()
model.fit(X, y)

print(model.predict([[33, 75]])[0])
```

### **Explanation**
Decision trees split data using rules like:
```
if temperature < 32 and humidity < 75 → Yes
```

---

# 🌳 4. Decision Tree Regressor
### ✔️ Predict continuous values using a regression tree.

```python
from sklearn.tree import DecisionTreeRegressor

X = [[1], [2], [3], [4]]
y = [1, 4, 9, 16]

model = DecisionTreeRegressor()
model.fit(X, y)

print(model.predict([[5]]))
```

---

# ⚙️ 5. Support Vector Machine (SVM)
### ✔️ Used for classification using maximum-margin hyperplane.

```python
from sklearn import svm

X = [[1,1],[2,2],[3,3],[8,8],[9,9]]
y = [0,0,0,1,1]

model = svm.SVC()
model.fit(X, y)

print(model.predict([[5, 5]]))
```

---

# 📩 6. Naïve Bayes (GaussianNB)
### ✔️ Used for classification assuming features are independent.

```python
from sklearn.naive_bayes import GaussianNB

X = [[1,20],[2,21],[3,22],[4,23]]
y = [0, 0, 1, 1]

model = GaussianNB()
model.fit(X, y)

print(model.predict([[2, 20]]))
```

---

# 🔢 7. KNN Classifier (From Scratch)
### ✔️ Example of manual ML without libraries.

```python
import numpy as np
from collections import Counter

def knn(x_train, y_train, x_test, k=3):
    distances = [np.linalg.norm(np.array(test) - np.array(train)) for train, test in zip(x_train, [x_test]*len(x_train))]
    k_indices = np.argsort(distances)[:k]
    k_labels = [y_train[i] for i in k_indices]
    return Counter(k_labels).most_common(1)[0][0]

X = [[1],[2],[3],[10]]
y = [0,0,0,1]

print(knn(X, y, [2], 3))
```

---

# 🔍 8. K-Means Clustering
### ✔️ Groups similar points into clusters.

```python
from sklearn.cluster import KMeans
import numpy as np

X = np.array([[1,2],[1,4],[1,0],[10,2],[10,4],[10,0]])

kmeans = KMeans(n_clusters=2)
kmeans.fit(X)

print("Labels:", kmeans.labels_)
print("Centers:", kmeans.cluster_centers_)
```

---

# 📊 9. Hierarchical Clustering

```python
from sklearn.cluster import AgglomerativeClustering
import numpy as np

X = np.array([[1,2],[2,3],[3,4],[10,10],[11,11]])

model = AgglomerativeClustering(n_clusters=2)
print(model.fit_predict(X))
```

---

# 🌲 10. Random Forest Classifier

```python
from sklearn.ensemble import RandomForestClassifier

X = [[1,2],[2,3],[3,4],[8,9],[9,10]]
y = [0, 0, 0, 1, 1]

model = RandomForestClassifier()
model.fit(X, y)

print(model.predict([[3,3]]))
```

---

# 🌲 11. Random Forest Regressor

```python
from sklearn.ensemble import RandomForestRegressor

X = [[1],[2],[3],[4],[5]]
y = [1,4,9,16,25]

model = RandomForestRegressor()
model.fit(X, y)

print(model.predict([[6]]))
```

---

# ⚡ 12. AdaBoost Classifier

```python
from sklearn.ensemble import AdaBoostClassifier

X = [[1],[2],[3],[4]]
y = [0,0,1,1]

model = AdaBoostClassifier()
model.fit(X, y)

print(model.predict([[3]]))
```

---

# 🎛 13. PCA (Principal Component Analysis)

```python
from sklearn.decomposition import PCA
import numpy as np

X = np.array([[1,2],[3,4],[5,6],[7,8]])

pca = PCA(n_components=1)
X_reduced = pca.fit_transform(X)

print(X_reduced)
```

---

# 🤖 14. Neural Network Classifier (MLPClassifier)

```python
from sklearn.neural_network import MLPClassifier

X = [[0,0],[0,1],[1,0],[1,1]]
y = [0,1,1,0]  # XOR

model = MLPClassifier(hidden_layer_sizes=(4,), max_iter=2000)
model.fit(X, y)

print(model.predict([[1,1]]))
```

---

# ➗ 15. Ridge Regression

```python
from sklearn.linear_model import Ridge

X = [[1],[2],[3],[4]]
y = [2,4,6,8]

model = Ridge(alpha=1.0)
model.fit(X, y)

print(model.predict([[5]]))
```

---

# 📐 16. Linear Regression (From Scratch)

```python
import numpy as np

X = np.array([1,2,3,4,5])
y = np.array([2,4,6,8,10])

m = np.sum((X - X.mean()) * (y - y.mean())) / np.sum((X - X.mean())**2)
b = y.mean() - m * X.mean()

print("Slope:", m, "Intercept:", b)
print("Prediction for 6:", m*6 + b)
```

---

# 📈 17. Sigmoid Function

```python
import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

print(sigmoid(0))
print(sigmoid(2))
```

