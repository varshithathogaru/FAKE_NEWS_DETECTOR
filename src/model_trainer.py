import logging
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

logging.basicConfig(level=logging.INFO)


class ModelTrainer:
    def __init__(self, config=None):
        self.config = config
        self.models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Naive Bayes": MultinomialNB(),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
        }

    def train(self, model_name, model, X_train, y_train):
        logging.info(f"Training {model_name}...")
        model.fit(X_train, y_train)
        return model

    def evaluate(self, model, X_test, y_test):
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

    def run_complete_training(self, X_train, X_test, y_train, y_test, save_models=True):
        results = {}
        for name, model in self.models.items():
            trained_model = self.train(name, model, X_train, y_train)
            metrics = self.evaluate(trained_model, X_test, y_test)
            results[name] = metrics
            logging.info(f"{name} - {metrics}")

            if save_models:
                joblib.dump(trained_model, f"models/{name.replace(' ', '_').lower()}.pkl")
                logging.info(f"Saved {name} model to models/ folder")

        return results
