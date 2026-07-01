import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

from pinn_model.network import PINN_ECR
from pinn_model.loss import pinn_loss, set_normalization_params

def prepare_data(csv_path='data/dataset.csv', batch_size=256, test_ratio=0.2, data_fraction=1.0):
    df = pd.read_csv(csv_path)
    mask = (df[['ne','nHp','nH2p','nH3p','Te']] > 0).all(axis=1)
    df_clean = df[mask].copy()
    print(f"原始样本数: {len(df)}, 过滤后剩余: {len(df_clean)}")
    
    # 稀疏数据实验：仅使用部分数据训练
    if data_fraction < 1.0:
        df_clean = df_clean.sample(frac=data_fraction, random_state=42)
        print(f"稀疏数据实验：仅使用 {len(df_clean)} 条数据训练")

    P = df_clean['P_mw'].values.reshape(-1, 1)
    p = df_clean['p_gas'].values.reshape(-1, 1)
    t = np.ones_like(P) * 1e-3

    y_raw = df_clean[['ne','nHp','nH2p','nH3p','Te']].values
    y_log = np.log(y_raw + 1e-8)

    X = np.hstack([P, p, t])

    # 鲁棒归一化
    X_low = np.percentile(X, 1, axis=0)
    X_high = np.percentile(X, 99, axis=0)
    X_scale = X_high - X_low
    X_scale[X_scale < 1e-8] = 1.0
    X_norm = (X - X_low) / X_scale

    y_low = np.percentile(y_log, 1, axis=0)
    y_high = np.percentile(y_log, 99, axis=0)
    y_scale = y_high - y_low
    y_scale[y_scale < 1e-8] = 1.0
    y_norm = (y_log - y_low) / y_scale

    X_train, X_val, y_train, y_val = train_test_split(X_norm, y_norm, test_size=test_ratio, random_state=42)

    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                  torch.tensor(y_train, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                torch.tensor(y_val, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    norm_params = {'X_min': X_low, 'X_max': X_high, 'y_min': y_low, 'y_max': y_high}

    # 设置 PINN 物理损失所需的归一化参数
    set_normalization_params(
        P_low=torch.tensor(X_low[0], dtype=torch.float32),
        P_scale=torch.tensor(X_scale[0], dtype=torch.float32),
        p_low=torch.tensor(X_low[1], dtype=torch.float32),
        p_scale=torch.tensor(X_scale[1], dtype=torch.float32),
        y_low=torch.tensor(y_low, dtype=torch.float32),
        y_scale=torch.tensor(y_scale, dtype=torch.float32)
    )

    return train_loader, val_loader, norm_params

def train_pinn(model, train_loader, val_loader, norm_params, epochs=5000, lr=1e-3, lambda_phys=0.01):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2000, gamma=0.5)

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        batch_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            loss = pinn_loss(model, (X_batch[:,0], X_batch[:,1], X_batch[:,2], y_batch),
                             lambda_phys=lambda_phys)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            batch_losses.append(loss.item())

        scheduler.step()
        avg_train_loss = np.mean(batch_losses)
        train_losses.append(avg_train_loss)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for X_val, y_val in val_loader:
                X_val, y_val = X_val.to(device), y_val.to(device)
                y_pred = model(X_val)
                loss_val = torch.mean((y_pred - y_val) ** 2)
                val_loss_sum += loss_val.item() * X_val.size(0)
        avg_val_loss = val_loss_sum / len(val_loader.dataset)
        val_losses.append(avg_val_loss)

        if epoch % 500 == 0:
            print(f"Epoch {epoch:5d} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")

    torch.save(model.state_dict(), 'data/best_model.pth')
    print("Model saved to data/best_model.pth")

    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.yscale('log')
    plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.legend(); plt.savefig('data/loss_curve.png'); plt.show()
    return train_losses, val_losses

if __name__ == '__main__':
    model = PINN_ECR(input_dim=3, output_dim=5)
    train_loader, val_loader, norm_params = prepare_data()
    train_pinn(model, train_loader, val_loader, norm_params, epochs=5000)