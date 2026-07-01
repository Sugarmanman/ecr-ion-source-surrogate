"""
Sparse-data interpolation test for ECR PINN revision.
Uses non-overlapping train/validation/test split generated in Step 1.
Reduced training subsets are sampled only from train_set.csv.
Outputs:
  metrics_sparse.csv
  sparse_predictions_test.csv
  fig_sparse_fHp_error.png
  fig_sparse_qn_residual.png
  step4_sparse_summary.md
Notes:
  This is a reproducible quick revision script. For final manuscript runs, increase hidden=128
  and epochs=1500--5000 if runtime permits.
"""
from pathlib import Path
import json, time, warnings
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

ETA = 0.1
LAMBDA_PHYS = 1e-4
FRACTIONS = [0.05, 0.10, 0.20, 0.50]
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 1000
HIDDEN = 128
LAYERS = 4
BATCH_SIZE = 128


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

    R_qn = (ne - (nHp + nH2p + nH3p)) / (ne + 1e-30)
    return {
        'ionization_residual_MSE': float(np.mean(R_ion ** 2)),
        'quasi_neutrality_residual_MSE': float(np.mean(R_qn ** 2)),
        'ionization_residual_abs_mean': float(np.mean(np.abs(R_ion))),
        'quasi_neutrality_residual_abs_mean': float(np.mean(np.abs(R_qn))),
    }


class MLP(nn.Module):
    def __init__(self, input_dim=2, output_dim=5, hidden=HIDDEN, layers=LAYERS):
        super().__init__()
        mods=[]; d=input_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        mods.append(nn.Linear(d, output_dim))
        self.net = nn.Sequential(*mods)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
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
    p_gas = torch.pow(torch.tensor(10.0, device=device), X_raw[:,1])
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
    R_qn = (ne - (nHp+nH2p+nH3p)) / (ne + 1e-30)
    L_qn = torch.mean(R_qn ** 2)
    return L_ion, L_qn


def train_nn(train_df, val_df, test_df, lambda_phys, seed):
    np.random.seed(seed); torch.manual_seed(seed)
    X_train, y_train = make_xy(train_df)
    X_val, y_val = make_xy(val_df)
    X_test, y_test = make_xy(test_df)
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train)
    Xtr_s = x_scaler.transform(X_train).astype(np.float32)
    Xva_s = x_scaler.transform(X_val).astype(np.float32)
    Xte_s = x_scaler.transform(X_test).astype(np.float32)
    ytr_s = y_scaler.transform(y_train).astype(np.float32)
    yva_s = y_scaler.transform(y_val).astype(np.float32)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=max(EPOCHS//2,1), gamma=0.5)
    ds = TensorDataset(torch.tensor(Xtr_s, dtype=torch.float32), torch.tensor(ytr_s, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    Xva_t = torch.tensor(Xva_s, dtype=torch.float32, device=device)
    yva_t = torch.tensor(yva_s, dtype=torch.float32, device=device)
    t0 = time.time(); best_val=float('inf'); best_state=None
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            xb=xb.to(device); yb=yb.to(device)
            pred=model(xb)
            data_loss=torch.mean((pred-yb)**2)
            if lambda_phys>0:
                li,lq=torch_residuals(pred, xb, x_scaler, y_scaler)
                loss=data_loss+lambda_phys*(li+ETA*lq)
            else:
                loss=data_loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),0.5)
            opt.step()
        sch.step()
        model.eval()
        with torch.no_grad():
            val_loss=torch.mean((model(Xva_t)-yva_t)**2).item()
        if val_loss<best_val:
            best_val=val_loss; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    runtime=time.time()-t0
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred_s=model(torch.tensor(Xte_s, dtype=torch.float32, device=device)).cpu().numpy()
    pred_y = y_scaler.inverse_transform(pred_s)
    return y_test, pred_y, X_test, runtime, best_val


def metrics(model_name, frac, seed, n_train, y_true, y_pred, X_raw, runtime, best_val):
    y_true_phys=y_to_phys(y_true); y_pred_phys=y_to_phys(y_pred)
    f_true=y_true_phys[:,1]/np.maximum(y_true_phys[:,1]+y_true_phys[:,2]+y_true_phys[:,3],1e-30)
    f_pred=y_pred_phys[:,1]/np.maximum(y_pred_phys[:,1]+y_pred_phys[:,2]+y_pred_phys[:,3],1e-30)
    res=compute_residuals_np(y_pred_phys, X_raw)
    d={
        'training_fraction': frac,
        'model': model_name,
        'seed': seed,
        'n_train': n_train,
        'log10_ne_RMSE': float(np.sqrt(mean_squared_error(y_true[:,0], y_pred[:,0]))),
        'Te_RMSE_eV': float(np.sqrt(mean_squared_error(y_true[:,4], y_pred[:,4]))),
        'Te_MAE_eV': float(mean_absolute_error(y_true[:,4], y_pred[:,4])),
        'fHp_MAE_percentage_points': float(mean_absolute_error(f_true, f_pred)*100.0),
        'fHp_RMSE_percentage_points': float(np.sqrt(mean_squared_error(f_true, f_pred))*100.0),
        'fHp_mean_relative_error_percent': float(np.mean(np.abs(f_pred-f_true)/np.maximum(np.abs(f_true),1e-12))*100.0),
        'fHp_R2': float(r2_score(f_true, f_pred)),
        'best_val_data_loss': float(best_val),
        'training_runtime_s': float(runtime),
    }
    d.update(res)
    return d, f_pred


def main():
    train_full=pd.read_csv(RESULTS/'train_set.csv')
    val_df=pd.read_csv(RESULTS/'val_set.csv')
    test_df=pd.read_csv(RESULTS/'test_set.csv')
    rows=[]; pred_rows=[]
    for frac in FRACTIONS:
        n=max(5, int(round(frac*len(train_full))))
        for seed in SEEDS:
            subset=train_full.sample(n=n, replace=False, random_state=seed).reset_index(drop=True)
            for name, lam in [('DataOnly_NN', 0.0), ('PhysicsRegularized_NN', LAMBDA_PHYS)]:
                y_true,y_pred,X_raw,runtime,best_val=train_nn(subset, val_df, test_df, lam, seed)
                row,f_pred=metrics(name, frac, seed, n, y_true,y_pred,X_raw,runtime,best_val)
                rows.append(row)
                if seed==0:
                    tmp=test_df[['P_mw','p','fHp']].copy()
                    tmp['training_fraction']=frac; tmp['model']=name; tmp['seed']=seed; tmp['fHp_pred']=f_pred
                    pred_rows.append(tmp)
                print(f"done frac={frac} seed={seed} model={name} fHpMAE={row['fHp_MAE_percentage_points']:.3f}", flush=True)
    m=pd.DataFrame(rows)
    m.to_csv(RESULTS/'metrics_sparse.csv', index=False)
    if pred_rows:
        pd.concat(pred_rows, ignore_index=True).to_csv(RESULTS/'sparse_predictions_test.csv', index=False)

    # Summary CSV with mean +/- std
    summary=m.groupby(['training_fraction','model']).agg({
        'n_train':'first',
        'Te_RMSE_eV':['mean','std'],
        'fHp_MAE_percentage_points':['mean','std'],
        'fHp_R2':['mean','std'],
        'quasi_neutrality_residual_MSE':['mean','std'],
        'ionization_residual_MSE':['mean','std'],
    })
    summary.columns=['_'.join([c for c in col if c]) for col in summary.columns.values]
    summary=summary.reset_index()
    summary.to_csv(RESULTS/'metrics_sparse_summary.csv', index=False)

    # Figure fH+ error
    plt.figure(figsize=(7,4.5))
    for name in ['DataOnly_NN','PhysicsRegularized_NN']:
        sub=summary[summary['model']==name].sort_values('training_fraction')
        plt.errorbar(sub['training_fraction']*100, sub['fHp_MAE_percentage_points_mean'],
                     yerr=sub['fHp_MAE_percentage_points_std'], marker='o', capsize=4, label=name)
    plt.xlabel('Training fraction from original training set (%)')
    plt.ylabel('fH+ MAE (percentage points)')
    plt.title('Sparse-data interpolation: proton-fraction error')
    plt.legend(); plt.tight_layout()
    plt.savefig(FIGS/'fig_sparse_fHp_error.png', dpi=300)
    plt.close()

    # Figure qn residual
    plt.figure(figsize=(7,4.5))
    for name in ['DataOnly_NN','PhysicsRegularized_NN']:
        sub=summary[summary['model']==name].sort_values('training_fraction')
        plt.errorbar(sub['training_fraction']*100, sub['quasi_neutrality_residual_MSE_mean'],
                     yerr=sub['quasi_neutrality_residual_MSE_std'], marker='o', capsize=4, label=name)
    plt.xlabel('Training fraction from original training set (%)')
    plt.ylabel('Quasi-neutrality residual MSE')
    plt.title('Sparse-data interpolation: quasi-neutrality residual')
    plt.legend(); plt.tight_layout()
    plt.savefig(FIGS/'fig_sparse_qn_residual.png', dpi=300)
    plt.close()

    meta={
        'fractions': FRACTIONS,
        'seeds': SEEDS,
        'epochs': EPOCHS,
        'hidden': HIDDEN,
        'layers': LAYERS,
        'batch_size': BATCH_SIZE,
        'lambda_phys_for_physics_regularized_nn': LAMBDA_PHYS,
        'eta': ETA,
        'note':'Reduced training subsets were sampled only from train_set.csv. The independent test_set.csv was never used during training or model selection.'
    }
    with open(RESULTS/'sparse_metadata.json','w') as f:
        json.dump(meta,f,indent=2)

    # Markdown summary
    lines=[]
    lines.append('# Step 4 sparse-data test summary\n')
    lines.append('Reduced training subsets were sampled only from train_set.csv. The independent test set was fixed and never used during training or model selection.\n')
    lines.append(summary.to_markdown(index=False))
    lines.append('\n\nInterpretation: these results evaluate sparse-data interpolation within the adopted 0D global-model parameter domain, not independent physical generalization to real ECR plasma.\n')
    with open(RESULTS/'step4_sparse_summary.md','w') as f:
        f.write('\n'.join(lines))
    print(summary)

if __name__=='__main__':
    main()

