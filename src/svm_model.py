from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib

def train_svm(X_train, y_train, X_test, y_test, save_path="saved_models/svm_model.pkl"):
    model = SVC(kernel='rbf', probability=True)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("SVM Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    joblib.dump(model, save_path)
    print(f"SVM model saved to {save_path}")
    return model

def predict_svm(model_path, X):
    model = joblib.load(model_path)
    preds = model.predict(X)
    probs = model.predict_proba(X)
    return preds, probs
