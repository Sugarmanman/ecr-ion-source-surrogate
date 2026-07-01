"""
Baseline surrogate comparison for ECR PINN revision.
Inputs: revision_calculation/results/train_set.csv, val_set.csv, test_set.csv
Outputs: metrics_baseline.csv, baseline_predictions_test.csv, fig_baseline_fHp_error.png
"""
from pathlib import Path
import time
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import torch
torch.set_num_threads(1)
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FIGS = ROOT / 'figures'
FIGS.mkdir(exist_ok=True)
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

TARGET_DENS = ['ne','nHp','nH2p','nH3p']
TARGETS = ['log_ne','log_nHp','log_nH2p','log_nH3p','Te']


def load_split():
    train = pd.read_csv(RESULTS / 'train_set.csv')
    val = pd.read_csv(RESULTS / 'val_set.csv')
    test = pd.read_csv(RESULTS / 'test_set.csv')
    return train, val, test


def make_xy(df):
    # Features: microwave power and log10 pressure. This avoids using a dummy time dimension.
    X = np.column_stack([df['P_mw'].values, np.log10(df['p'].values)])
    y = np.column_stack([
        np.log10(df['ne'].values),
        np.log10(df['nHp'].values),
        np.log10(df['nH2p'].values),
        np.log10(df['nH3p'].values),
        df['Te'].values,
    ])
    return X.astype(np.float32), y.astype(np.float32)


def y_to_phys(y):
    # y columns are [log10(ne), log10(nHp), log10(nH2p), log10(nH3p), Te]
    out = np.zeros_like(y, dtype=np.float64)
    out[:, :4] = np.power(10.0, y[:, :4])
    out[:, 4] = y[:, 4]
    return out


def compute_residuals(y_phys, X_raw):
    # Returns mean squared ionization residual and quasi-neutrality residual.
    ne = np.maximum(y_phys[:,0], 1e-30)
    nHp = np.maximum(y_phys[:,1], 1e-30)
    nH2p = np.maximum(y_phys[:,2], 1e-30)
    nH3p = np.maximum(y_phys[:,3], 1e-30)
    Te = np.clip(y_phys[:,4], 0.1, 50.0)
    p_gas = np.power(10.0, X_raw[:,1])  # X_raw second column is log10(p)

    e_c = 1.602e-19
    m_i = 1.67e-27
    kB = 1.38e-23
    T_gas = 400.0
    D = 0.05
    L = 5.0

    u_B = np.sqrt(2 * Te * e_c / m_i) * 100.0
    alpha_iz_H = 2.0e-8 * np.sqrt(Te) * np.exp(-13.6/Te) / (1.0 + Te/13.6)
    alpha_iz_H2 = 3.0e-8 * np.sqrt(Te) * np.exp(-15.4/Te) / (1.0 + Te/15.4)
    alpha_sum = alpha_iz_H + alpha_iz_H2
    n_gas = p_gas / (kB * T_gas) * 1e-6
    nH2 = n_gas * (1.0 - D)

    ionization_rate = alpha_sum * nH2
    loss_rate = u_B / L
    R_ion = (ionization_rate - loss_rate) / (loss_rate + 1e-10)
    L_ion = float(np.mean(R_ion**2))

    R_qn = (ne - (nHp + nH2p + nH3p)) / (ne + 1e-30)
    L_qn = float(np.mean(R_qn**2))
    return L_ion, L_qn


def compute_metrics(model_name, y_true, y_pred, X_test_raw):
    y_true_phys = y_to_phys(y_true)
    y_pred_phys = y_to_phys(y_pred)
    true_ions = y_true_phys[:,1] + y_true_phys[:,2] + y_true_phys[:,3]
    pred_ions = y_pred_phys[:,1] + y_pred_phys[:,2] + y_pred_phys[:,3]
    f_true = y_true_phys[:,1] / np.maximum(true_ions, 1e-30)
    f_pred = y_pred_phys[:,1] / np.maximum(pred_ions, 1e-30)

    ion_res, qn_res = compute_residuals(y_pred_phys, X_test_raw)

    # Note: ne is constant in this dataset; R2 for ne is not meaningful and is not reported.
    metrics = {
        'model': model_name,
        'log10_ne_RMSE': np.sqrt(mean_squared_error(y_true[:,0], y_pred[:,0])),
        'Te_RMSE_eV': np.sqrt(mean_squared_error(y_true[:,4], y_pred[:,4])),
        'Te_MAE_eV': mean_absolute_error(y_true[:,4], y_pred[:,4]),
        'fHp_MAE_percentage_points': mean_absolute_error(f_true, f_pred) * 100.0,
        'fHp_RMSE_percentage_points': np.sqrt(mean_squared_error(f_true, f_pred)) * 100.0,
        'fHp_mean_relative_error_percent': float(np.mean(np.abs(f_pred - f_true) / np.maximum(np.abs(f_true), 1e-12)) * 100.0),
        'fHp_R2': r2_score(f_true, f_pred),
        'ionization_residual_MSE': ion_res,
        'quasi_neutrality_residual_MSE': qn_res,
    }
    return metrics, f_pred


class MLP(nn.Module):
    def __init__(self, input_dim=2, output_dim=5, hidden=128, layers=4):
        super().__init__()
        mods = []
        d = input_dim
        for _ in range(layers):
            mods.append(nn.Linear(d, hidden))
            mods.append(nn.Tanh())
            d = hidden
        mods.append(nn.Linear(d, output_dim))
        self.net = nn.Sequential(*mods)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    def forward(self, x):
        return self.net(x)


def torch_residuals(y_scaled_pred, X_scaled, x_scaler, y_scaler):
    # Convert scaled output to physical variables inside torch.
    device = y_scaled_pred.device
    y_mean = torch.tensor(y_scaler.mean_, dtype=torch.float32, device=device)
    y_scale = torch.tensor(y_scaler.scale_, dtype=torch.float32, device=device)
    x_mean = torch.tensor(x_scaler.mean_, dtype=torch.float32, device=device)
    x_scale = torch.tensor(x_scaler.scale_, dtype=torch.float32, device=device)

    y = y_scaled_pred * y_scale + y_mean
    X_raw = X_scaled * x_scale + x_mean
    logp = X_raw[:,1]
    p_gas = torch.pow(torch.tensor(10.0, device=device), logp)

    ne = torch.clamp(torch.pow(torch.tensor(10.0, device=device), y[:,0]), min=1e-30)
    nHp = torch.clamp(torch.pow(torch.tensor(10.0, device=device), y[:,1]), min=1e-30)
    nH2p = torch.clamp(torch.pow(torch.tensor(10.0, device=device), y[:,2]), min=1e-30)
    nH3p = torch.clamp(torch.pow(torch.tensor(10.0, device=device), y[:,3]), min=1e-30)
    Te = torch.clamp(y[:,4], min=0.1, max=50.0)

    e_c = 1.602e-19
    m_i = 1.67e-27
    kB = 1.38e-23
    T_gas = 400.0
    D = 0.05
    L = 5.0
    u_B = torch.sqrt(2 * Te * e_c / m_i) * 100.0
    alpha_iz_H = 2.0e-8 * torch.sqrt(Te) * torch.exp(-13.6/Te) / (1.0 + Te/13.6)
    alpha_iz_H2 = 3.0e-8 * torch.sqrt(Te) * torch.exp(-15.4/Te) / (1.0 + Te/15.4)
    n_gas = p_gas / (kB * T_gas) * 1e-6
    nH2 = n_gas * (1.0 - D)
    ionization_rate = (alpha_iz_H + alpha_iz_H2) * nH2
    loss_rate = u_B / L
    R_ion = (ionization_rate - loss_rate) / (loss_rate + 1e-10)
    L_ion = torch.mean(R_ion**2)

    R_qn = (ne - (nHp + nH2p + nH3p)) / (ne + 1e-30)
    L_qn = torch.mean(R_qn**2)
    return L_ion, L_qn


def train_nn(name, X_train_s, y_train_s, X_val_s, y_val_s, X_test_s, x_scaler, y_scaler, lambda_phys=0.0, eta=0.1, epochs=80, batch_size=256):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=max(epochs//2, 1), gamma=0.5)
    ds = TensorDataset(torch.tensor(X_train_s, dtype=torch.float32), torch.tensor(y_train_s, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val_s, dtype=torch.float32, device=device)
    best_val = float('inf')
    best_state = None
    history = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        total_vals = []
        data_vals = []
        ion_vals = []
        qn_vals = []
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            pred = model(xb)
            data_loss = torch.mean((pred - yb)**2)
            if lambda_phys > 0:
                L_ion, L_qn = torch_residuals(pred, xb, x_scaler, y_scaler)
                loss = data_loss + lambda_phys * (L_ion + eta * L_qn)
            else:
                L_ion = torch.tensor(0., device=device); L_qn = torch.tensor(0., device=device)
                loss = data_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            total_vals.append(float(loss.detach().cpu()))
            data_vals.append(float(data_loss.detach().cpu()))
            ion_vals.append(float(L_ion.detach().cpu()))
            qn_vals.append(float(L_qn.detach().cpu()))
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_data_loss = torch.mean((val_pred - y_val_t)**2).item()
        if val_data_loss < best_val:
            best_val = val_data_loss
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if ep % 50 == 0 or ep == epochs-1:
            history.append({
                'epoch': ep,
                'model': name,
                'train_total_loss': np.mean(total_vals),
                'train_data_loss': np.mean(data_vals),
                'train_ion_loss_raw': np.mean(ion_vals),
                'train_qn_loss_raw': np.mean(qn_vals),
                'train_weighted_phys_loss': lambda_phys * (np.mean(ion_vals) + eta*np.mean(qn_vals)),
                'val_data_loss': val_data_loss,
            })
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_test_s = model(torch.tensor(X_test_s, dtype=torch.float32, device=device)).cpu().numpy()
    runtime = time.time() - t0
    return pred_test_s, history, runtime


def main():
    train, val, test = load_split()
    X_train_raw, y_train = make_xy(train)
    X_val_raw, y_val = make_xy(val)
    X_test_raw, y_test = make_xy(test)

    x_scaler = StandardScaler().fit(X_train_raw)
    y_scaler = StandardScaler().fit(y_train)
    X_train_s = x_scaler.transform(X_train_raw)
    X_val_s = x_scaler.transform(X_val_raw)
    X_test_s = x_scaler.transform(X_test_raw)
    y_train_s = y_scaler.transform(y_train)
    y_val_s = y_scaler.transform(y_val)

    models = {
        'Ridge': Ridge(alpha=1.0),
        'ElasticNet': MultiOutputRegressor(ElasticNet(alpha=1e-4, l1_ratio=0.2, max_iter=10000, random_state=SEED)),
        'SVR_RBF': MultiOutputRegressor(SVR(kernel='rbf', C=10.0, epsilon=0.01, gamma='scale')),
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=SEED, min_samples_leaf=2, n_jobs=-1),
        'GradientBoosting': MultiOutputRegressor(GradientBoostingRegressor(random_state=SEED, n_estimators=100, max_depth=3)),
    }

    all_metrics = []
    pred_records = pd.DataFrame({'P_mw': test['P_mw'].values, 'p': test['p'].values})
    true_phys = y_to_phys(y_test)
    f_true = true_phys[:,1] / (true_phys[:,1]+true_phys[:,2]+true_phys[:,3])
    pred_records['fHp_true'] = f_true

    for name, model in models.items():
        print('Training baseline:', name)
        t0 = time.time()
        model.fit(X_train_s, y_train_s)
        pred_s = model.predict(X_test_s)
        pred = y_scaler.inverse_transform(pred_s)
        metrics, f_pred = compute_metrics(name, y_test, pred, X_test_raw)
        metrics['training_runtime_s'] = time.time() - t0
        all_metrics.append(metrics)
        pred_records[f'fHp_pred_{name}'] = f_pred

    # Neural nets
    for name, lam in [('DataOnly_NN_lambda0', 0.0), ('PhysicsRegularized_NN_lambda1e-4', 1e-4)]:
        print('Training NN:', name)
        pred_s, history, runtime = train_nn(name, X_train_s, y_train_s, X_val_s, y_val_s, X_test_s, x_scaler, y_scaler, lambda_phys=lam, epochs=1500)
        pd.DataFrame(history).to_csv(RESULTS / f'history_{name}.csv', index=False)
        pred = y_scaler.inverse_transform(pred_s)
        metrics, f_pred = compute_metrics(name, y_test, pred, X_test_raw)
        metrics['training_runtime_s'] = runtime
        all_metrics.append(metrics)
        pred_records[f'fHp_pred_{name}'] = f_pred

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(RESULTS / 'metrics_baseline.csv', index=False)
    pred_records.to_csv(RESULTS / 'baseline_predictions_test.csv', index=False)

    # Plot fHp errors
    plt.figure(figsize=(9,5))
    order = metrics_df.sort_values('fHp_MAE_percentage_points')['model'].tolist()
    vals = [metrics_df.loc[metrics_df['model']==m, 'fHp_MAE_percentage_points'].iloc[0] for m in order]
    plt.barh(order, vals)
    plt.xlabel('fH+ MAE (percentage points)')
    plt.title('Baseline surrogate comparison on independent test set')
    plt.tight_layout()
    plt.savefig(FIGS / 'fig_baseline_fHp_error.png', dpi=300)
    plt.close()

    # Save compact metadata
    meta = {
        'seed': SEED,
        'features': ['P_mw', 'log10(p)'],
        'targets': TARGETS,
        'train_size': len(train), 'val_size': len(val), 'test_size': len(test),
        'note': 'Electron density varies after the absorbed-power-balance correction; log10(ne) metrics are reported together with ion-fraction metrics.'
    }
    (RESULTS / 'baseline_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(metrics_df.to_string(index=False))

if __name__ == '__main__':
    main()

