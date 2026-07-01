"""
Lambda_phys ablation for ECR PINN revision.
Inputs: revision_calculation/results/train_set.csv, val_set.csv, test_set.csv
Outputs:
  metrics_lambda_ablation.csv
  lambda_ablation_predictions_test.csv
  history_lambda_<value>.csv
  loss_decomposition_lambda1e-4.csv
  fig_lambda_ablation_fHp_qn.png
  fig2_loss_decomposition.png
Notes:
  This is a reproducible quick revision script. For final manuscript runs, increase hidden=128
  and epochs=1500--5000 if runtime permits.
"""
from pathlib import Path
import json
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import torch
torch.set_num_threads(1)
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FIGS = ROOT / 'figures'
FIGS.mkdir(exist_ok=True)
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

LAMBDAS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
ETA = 0.1
EPOCHS = 1500
HIDDEN = 128
LAYERS = 4
BATCH_SIZE = 256


def load_split():
    return (pd.read_csv(RESULTS / 'train_set.csv'),
            pd.read_csv(RESULTS / 'val_set.csv'),
            pd.read_csv(RESULTS / 'test_set.csv'))


def make_xy(df):
    X = np.column_stack([df['P_mw'].values, np.log10(df['p'].values)]).astype(np.float32)
    y = np.column_stack([
        np.log10(df['ne'].values),
        np.log10(df['nHp'].values),
        np.log10(df['nH2p'].values),
        np.log10(df['nH3p'].values),
        df['Te'].values,
    ]).astype(np.float32)
    return X, y


def y_to_phys(y):
    out = np.zeros_like(y, dtype=np.float64)
    out[:, :4] = np.power(10.0, y[:, :4])
    out[:, 4] = y[:, 4]
    return out


def compute_residuals_np(y_phys, X_raw):
    ne = np.maximum(y_phys[:,0], 1e-30)
    nHp = np.maximum(y_phys[:,1], 1e-30)
    nH2p = np.maximum(y_phys[:,2], 1e-30)
    nH3p = np.maximum(y_phys[:,3], 1e-30)
    Te = np.clip(y_phys[:,4], 0.1, 50.0)
    p_gas = np.power(10.0, X_raw[:,1])

    e_c = 1.602e-19
    m_i = 1.67e-27
    kB = 1.38e-23
    T_gas = 400.0
    D = 0.05
    L = 5.0

    u_B = np.sqrt(2 * Te * e_c / m_i) * 100.0
    alpha_iz_H = 2.0e-8 * np.sqrt(Te) * np.exp(-13.6/Te) / (1.0 + Te/13.6)
    alpha_iz_H2 = 3.0e-8 * np.sqrt(Te) * np.exp(-15.4/Te) / (1.0 + Te/15.4)
    n_gas = p_gas / (kB * T_gas) * 1e-6
    nH2 = n_gas * (1.0 - D)
    ionization_rate = (alpha_iz_H + alpha_iz_H2) * nH2
    loss_rate = u_B / L
    R_ion = (ionization_rate - loss_rate) / (loss_rate + 1e-10)
    L_ion = float(np.mean(R_ion ** 2))
    ion_abs_mean = float(np.mean(np.abs(R_ion)))

    R_qn = (ne - (nHp + nH2p + nH3p)) / (ne + 1e-30)
    L_qn = float(np.mean(R_qn ** 2))
    qn_abs_mean = float(np.mean(np.abs(R_qn)))
    return L_ion, L_qn, ion_abs_mean, qn_abs_mean


class MLP(nn.Module):
    def __init__(self, input_dim=2, output_dim=5, hidden=HIDDEN, layers=LAYERS):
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
    device = y_scaled_pred.device
    y_mean = torch.tensor(y_scaler.mean_, dtype=torch.float32, device=device)
    y_scale = torch.tensor(y_scaler.scale_, dtype=torch.float32, device=device)
    x_mean = torch.tensor(x_scaler.mean_, dtype=torch.float32, device=device)
    x_scale = torch.tensor(x_scaler.scale_, dtype=torch.float32, device=device)

    y = y_scaled_pred * y_scale + y_mean
    X_raw = X_scaled * x_scale + x_mean
    logp = X_raw[:, 1]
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
    L_ion = torch.mean(R_ion ** 2)

    R_qn = (ne - (nHp + nH2p + nH3p)) / (ne + 1e-30)
    L_qn = torch.mean(R_qn ** 2)
    return L_ion, L_qn


def compute_metrics(lambda_phys, y_true, y_pred, X_raw, history_runtime):
    y_true_phys = y_to_phys(y_true)
    y_pred_phys = y_to_phys(y_pred)
    f_true = y_true_phys[:,1] / np.maximum(y_true_phys[:,1] + y_true_phys[:,2] + y_true_phys[:,3], 1e-30)
    f_pred = y_pred_phys[:,1] / np.maximum(y_pred_phys[:,1] + y_pred_phys[:,2] + y_pred_phys[:,3], 1e-30)
    L_ion, L_qn, ion_abs, qn_abs = compute_residuals_np(y_pred_phys, X_raw)

    return {
        'lambda_phys': lambda_phys,
        'log10_ne_RMSE': np.sqrt(mean_squared_error(y_true[:,0], y_pred[:,0])),
        'Te_RMSE_eV': np.sqrt(mean_squared_error(y_true[:,4], y_pred[:,4])),
        'Te_MAE_eV': mean_absolute_error(y_true[:,4], y_pred[:,4]),
        'fHp_MAE_percentage_points': mean_absolute_error(f_true, f_pred) * 100.0,
        'fHp_RMSE_percentage_points': np.sqrt(mean_squared_error(f_true, f_pred)) * 100.0,
        'fHp_mean_relative_error_percent': float(np.mean(np.abs(f_pred - f_true) / np.maximum(np.abs(f_true), 1e-12)) * 100.0),
        'fHp_R2': r2_score(f_true, f_pred),
        'ionization_residual_MSE': L_ion,
        'quasi_neutrality_residual_MSE': L_qn,
        'ionization_residual_abs_mean': ion_abs,
        'quasi_neutrality_residual_abs_mean': qn_abs,
        'training_runtime_s': history_runtime,
    }, f_pred


def train_one(lambda_phys, X_train_s, y_train_s, X_val_s, y_val_s, X_test_s, x_scaler, y_scaler):
    # Reset seed per lambda to make differences from lambda, not random initialization.
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=max(EPOCHS//2, 1), gamma=0.5)
    ds = TensorDataset(torch.tensor(X_train_s, dtype=torch.float32), torch.tensor(y_train_s, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val_s, dtype=torch.float32, device=device)
    X_train_t = torch.tensor(X_train_s, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train_s, dtype=torch.float32, device=device)

    best_state = None
    best_val = float('inf')
    history = []
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            pred = model(xb)
            data_loss = torch.mean((pred - yb)**2)
            if lambda_phys > 0:
                L_ion, L_qn = torch_residuals(pred, xb, x_scaler, y_scaler)
                loss = data_loss + lambda_phys * (L_ion + ETA * L_qn)
            else:
                L_ion = torch.tensor(0., device=device); L_qn = torch.tensor(0., device=device)
                loss = data_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            pred_train = model(X_train_t)
            train_data_loss = torch.mean((pred_train - y_train_t)**2)
            train_ion_raw, train_qn_raw = torch_residuals(pred_train, X_train_t, x_scaler, y_scaler)
            train_weighted_phys = lambda_phys * (train_ion_raw + ETA * train_qn_raw)
            train_total = train_data_loss + train_weighted_phys
            pred_val = model(X_val_t)
            val_data_loss = torch.mean((pred_val - y_val_t)**2)
            val_ion_raw, val_qn_raw = torch_residuals(pred_val, X_val_t, x_scaler, y_scaler)
        val_loss_float = float(val_data_loss.cpu())
        if val_loss_float < best_val:
            best_val = val_loss_float
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({
            'epoch': ep,
            'lambda_phys': lambda_phys,
            'train_data_loss': float(train_data_loss.cpu()),
            'val_data_loss': val_loss_float,
            'train_ion_loss_raw': float(train_ion_raw.cpu()),
            'train_qn_loss_raw': float(train_qn_raw.cpu()),
            'train_weighted_phys_loss': float(train_weighted_phys.cpu()),
            'train_total_loss': float(train_total.cpu()),
            'val_ion_loss_raw': float(val_ion_raw.cpu()),
            'val_qn_loss_raw': float(val_qn_raw.cpu()),
        })
    runtime = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_test_s = model(torch.tensor(X_test_s, dtype=torch.float32, device=device)).cpu().numpy()
    return pred_test_s, pd.DataFrame(history), runtime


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

    metrics = []
    pred_records = pd.DataFrame({'P_mw': test['P_mw'].values, 'p': test['p'].values})
    true_phys = y_to_phys(y_test)
    f_true = true_phys[:,1] / (true_phys[:,1]+true_phys[:,2]+true_phys[:,3])
    pred_records['fHp_true'] = f_true

    full_history = []
    for lam in LAMBDAS:
        label = f"{lam:.0e}" if lam > 0 else "0"
        print(f"Training lambda_phys={lam}")
        pred_s, hist, runtime = train_one(lam, X_train_s, y_train_s, X_val_s, y_val_s, X_test_s, x_scaler, y_scaler)
        hist.to_csv(RESULTS / f'history_lambda_{label}.csv', index=False)
        full_history.append(hist)
        pred = y_scaler.inverse_transform(pred_s)
        row, f_pred = compute_metrics(lam, y_test, pred, X_test_raw, runtime)
        metrics.append(row)
        pred_records[f'fHp_pred_lambda_{label}'] = f_pred

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(RESULTS / 'metrics_lambda_ablation.csv', index=False)
    pred_records.to_csv(RESULTS / 'lambda_ablation_predictions_test.csv', index=False)
    pd.concat(full_history, ignore_index=True).to_csv(RESULTS / 'loss_decomposition_all_lambdas.csv', index=False)

    # Save the selected lambda loss decomposition separately.
    selected_hist = [h for h in full_history if np.isclose(h['lambda_phys'].iloc[0], 1e-4)]
    if selected_hist:
        selected_hist[0].to_csv(RESULTS / 'loss_decomposition_lambda1e-4.csv', index=False)

    # Plot ablation metric summary.
    plot_df = metrics_df.copy()
    plot_df['lambda_label'] = plot_df['lambda_phys'].map(lambda v: '0' if v == 0 else f'{v:.0e}')
    fig, ax1 = plt.subplots(figsize=(8, 5))
    x = np.arange(len(plot_df))
    ax1.plot(x, plot_df['fHp_MAE_percentage_points'], marker='o', label='fH+ MAE (pp)')
    ax1.set_ylabel('fH+ MAE (percentage points)')
    ax1.set_xlabel('lambda_phys')
    ax1.set_xticks(x)
    ax1.set_xticklabels(plot_df['lambda_label'])
    ax2 = ax1.twinx()
    ax2.plot(x, plot_df['quasi_neutrality_residual_MSE'], marker='s', label='QN residual MSE')
    ax2.set_ylabel('Quasi-neutrality residual MSE')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
    plt.title('Effect of physics-regularization weight')
    plt.tight_layout()
    plt.savefig(FIGS / 'fig_lambda_ablation_fHp_qn.png', dpi=300)
    plt.close()

    # Plot loss decomposition for lambda=1e-4.
    if selected_hist:
        h = selected_hist[0]
        plt.figure(figsize=(9, 5))
        for col, label in [
            ('train_data_loss', 'Training data loss'),
            ('val_data_loss', 'Validation data loss'),
            ('train_ion_loss_raw', 'Raw ionization loss'),
            ('train_qn_loss_raw', 'Raw quasi-neutrality loss'),
            ('train_weighted_phys_loss', 'Weighted physics contribution'),
            ('train_total_loss', 'Total training loss'),
        ]:
            vals = np.maximum(h[col].values, 1e-12)
            plt.plot(h['epoch'], vals, label=label)
        plt.yscale('log')
        plt.xlabel('Epoch')
        plt.ylabel('Loss / residual')
        plt.title('Loss decomposition for lambda_phys = 1e-4')
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(FIGS / 'fig2_loss_decomposition.png', dpi=300)
        plt.close()

    meta = {
        'seed': SEED,
        'lambdas': LAMBDAS,
        'eta': ETA,
        'epochs': EPOCHS,
        'hidden': HIDDEN,
        'layers': LAYERS,
        'batch_size': BATCH_SIZE,
        'features': ['P_mw', 'log10(p)'],
        'targets': ['log10(ne)', 'log10(nHp)', 'log10(nH2p)', 'log10(nH3p)', 'Te'],
        'note': 'Local manuscript run. Electron density varies after the absorbed-power-balance correction.'
    }
    (RESULTS / 'lambda_ablation_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    summary_lines = []
    summary_lines.append('# Step 3 lambda_phys ablation summary\n')
    summary_lines.append(f'- Trained lambda_phys values: {LAMBDAS}\n')
    summary_lines.append(f'- Local run settings: hidden={HIDDEN}, layers={LAYERS}, epochs={EPOCHS}, batch_size={BATCH_SIZE}\n')
    summary_lines.append('- Important: the current dataset has constant ne = 7.4e10 cm^-3, so ne accuracy should not be emphasized.\n')
    best_f = metrics_df.sort_values('fHp_MAE_percentage_points').iloc[0]
    best_qn = metrics_df.sort_values('quasi_neutrality_residual_MSE').iloc[0]
    summary_lines.append(f"- Best fH+ MAE in this run: lambda={best_f['lambda_phys']}, MAE={best_f['fHp_MAE_percentage_points']:.4f} percentage points.\n")
    summary_lines.append(f"- Lowest quasi-neutrality residual in this run: lambda={best_qn['lambda_phys']}, QN MSE={best_qn['quasi_neutrality_residual_MSE']:.6g}.\n")
    summary_lines.append('- Recommended manuscript wording: lambda_phys should be described as a balanced soft-constraint weight, not as a guarantee of strict equation satisfaction.\n')
    (RESULTS / 'step3_lambda_ablation_summary.md').write_text(''.join(summary_lines), encoding='utf-8')

    print(metrics_df.to_string(index=False))

if __name__ == '__main__':
    main()

