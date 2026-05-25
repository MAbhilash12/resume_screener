import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

class ModelTrainer:
    def __init__(self):
        self.model_path = "artifacts/model.pkl"

    def initiate_model_training(self, X_train, X_test, y_train, y_test):
        model = LogisticRegression(max_iter=1000)

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        print(f"Model Accuracy: {acc}")

        with open(self.model_path, "wb") as f:
            pickle.dump(model, f)

        return acc