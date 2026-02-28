import shap
import joblib
import matplotlib.pyplot as plt
import torch
import pandas as pd
from   multimodal_model import TabularModel
import os

def explain_svm_model(X, model_path="saved_models/svm_model.pkl", output_dir="outputs/shap_plots/"):
    os.makedirs(output_dir, exist_ok=True)
    
    model = joblib.load(model_path)
    # Pass X as DataFrame with feature names to avoid warnings
    explainer = shap.Explainer(model.predict, X)
    shap_values = explainer(X)
    
    shap.summary_plot(shap_values, X, show=False)
    plt.savefig(os.path.join(output_dir, "svm_shap_summary.png"))
    plt.close()


def explain_deep_model(X_df, model_path="saved_models/best_model_3features.pth", output_dir="outputs/shap_plots/"):
    os.makedirs(output_dir, exist_ok=True)

    model = TabularModel(X_df.shape[1])
    model.load_state_dict(torch.load(model_path))
    model.eval()

    def model_wrapper(x_numpy):
        x_tensor = torch.tensor(x_numpy, dtype=torch.float32)
        return model(x_tensor).detach().numpy()

    X = X_df.values  # Convert DataFrame to NumPy before passing to explainer
    explainer = shap.Explainer(model_wrapper, X)
    shap_values = explainer(X)

    shap.summary_plot(shap_values, X_df, show=False)
    plt.savefig(os.path.join(output_dir, "deep_shap_summary.png"))
    plt.close()



if __name__ == "__main__":
    # Load your dataset
    df = pd.read_csv("data/processed/clinical_data.csv")

    # ✅ Use only the features the model was trained on
    INPUT_FEATURES = ["age", "wbc", "rbc"]
    X = df[INPUT_FEATURES]

    print("[INFO] Generating SHAP explanations for SVM model...")
    explain_svm_model(X)

    print("[INFO] Generating SHAP explanations for Deep Learning model...")
    explain_deep_model(X)

    print("[INFO] SHAP explanation plots saved in outputs/shap_plots/")
