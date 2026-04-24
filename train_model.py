import pickle
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

def save_model_and_accuracy():
    iris = load_iris()
    X = iris.data
    y = iris.target
    target_names = iris.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    with open('models/knn_model.pkl', 'wb') as f:
        pickle.dump(knn, f)

    with open('models/accuracy.txt', 'w') as f:
        f.write(str(accuracy))

    feature_ranges = {
        'sepal_length': {'min': float(X[:, 0].min()), 'max': float(X[:, 0].max())},
        'sepal_width': {'min': float(X[:, 1].min()), 'max': float(X[:, 1].max())},
        'petal_length': {'min': float(X[:, 2].min()), 'max': float(X[:, 2].max())},
        'petal_width': {'min': float(X[:, 3].min()), 'max': float(X[:, 3].max())}
    }

    with open('models/feature_ranges.pkl', 'wb') as f:
        pickle.dump(feature_ranges, f)

    with open('models/target_names.pkl', 'wb') as f:
        pickle.dump(target_names, f)

    print(f"模型训练完成！")
    print(f"测试集准确率: {accuracy:.4f}")
    print(f"特征范围: {feature_ranges}")
    print(f"鸢尾花种类: {list(target_names)}")

    return accuracy, feature_ranges, target_names

if __name__ == '__main__':
    save_model_and_accuracy()
