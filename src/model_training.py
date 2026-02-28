
# src/model_training.py
import argparse
import torch
from torch.utils.data import TensorDataset, DataLoader
from data_preprocessing import load_and_split_data
from multimodal_model import TabularModel
from svm_model import train_svm
import os

def train_deep_model(X_train, y_train, X_test, y_test):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TabularModel(X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()

    train_ds = TensorDataset(torch.tensor(X_train.values).float(), torch.tensor(y_train.values).long())
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    for epoch in range(10):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    os.makedirs("saved_models", exist_ok=True)
    torch.save(model.state_dict(), "saved_models/best_model_3features.pth")
    print("✅ Deep model trained and saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_svm", action="store_true")
    args = parser.parse_args()

    # Load split data
    X_train, X_test, y_train, y_test = load_and_split_data("data/processed/clinical_data.csv")

    if args.use_svm:
        train_svm(X_train, y_train, X_test, y_test)
    else:
        train_deep_model(X_train, y_train, X_test, y_test)
