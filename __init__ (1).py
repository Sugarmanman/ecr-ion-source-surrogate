import numpy as np
from scipy.constants import e, k as kB

# ---------- 物理常数 ----------
m_i = 1.67e-27    # 质子质量 (kg)

# ---------- PMECR II 装置参数 (PKU论文) ----------
V_chamber = 160.0     # cm^3
L = 5.0               # cm, 特征长度
V_ECR = 60.0          # cm^3, ECR区域体积

def estimate_Te(p_gas):
    """由PKU论文图6a估算电子温度 Te (eV)"""
    p_Pa = max(p_gas, 1e-5)
    log10p = np.log10(p_Pa)
    Te = 15.0 - (log10p + 4) * 7.0
    return max(Te, 0.5)

def estimate_D(p_gas, P_mw):
    """由PKU论文公式(20)估算离解度 D"""
    p_3 = p_gas * 1e3
    exponent = -1.00402 - 0.00218 * P_mw
    D_percent = 0.5048 * (p_3 ** exponent)
    D = D_percent / 100.0
    return max(min(D, 0.5), 0.01)

def rate_coefficients(Te):
    """返回12个反应的速率系数 (cm^3/s)"""
    Te = max(Te, 0.1)
    alpha = np.zeros(12)
    alpha[0] = 1.0e-8 * np.exp(-8.8/Te)
    alpha[1] = 0.0
    alpha[2] = 2.0e-8 * np.sqrt(Te) * np.exp(-13.6/Te) / (1.0 + Te/13.6)
    alpha[3] = 1.0e-8 * np.exp(-15.4/Te)
    alpha[4] = 3.0e-8 * np.sqrt(Te) * np.exp(-15.4/Te) / (1.0 + Te/15.4)
    alpha[5] = 5.0e-8 * (0.1/Te)**0.5
    alpha[6] = 2.1e-9
    alpha[7] = 1.0e-8 * np.exp(-10.0/Te)
    alpha[8] = 5.0e-8 * (0.1/Te)**0.5
    alpha[9] = 1.0e-10 * np.exp(-17.0/Te)
    alpha[10] = 1.0e-11 * np.exp(-30.0/Te)
    alpha[11] = 1.0e-9 * np.exp(-15.0/Te)
    return alpha

def solve_heavy_particle_balance(ne, nH, nH2, Te):
    """求解 H+, H2+, H3+ 的稳态密度 (cm^-3)"""
    a = rate_coefficients(Te)
    u_B = np.sqrt(2 * Te * e / m_i) * 100.0
    tau_i = L / u_B
    nu_loss = 1.0 / tau_i

    M = np.array([
        [-nu_loss, a[5]*ne + a[11]*ne, a[7]*ne],
        [0.0, -(nu_loss + a[5]*ne + a[11]*ne + a[6]*nH2), 0.0],
        [0.0, a[6]*nH2, -(nu_loss + a[7]*ne + a[8]*ne)]
    ])
    b = np.array([
        -(a[2]*nH*ne + a[3]*nH2*ne + a[9]*nH2*ne + 2*a[10]*nH2*ne),
        -(a[4]*nH2*ne),
        0.0
    ])

    try:
        x = np.linalg.solve(M, b)
    except np.linalg.LinAlgError:
        x = np.zeros(3)

    nHp, nH2p, nH3p = max(x[0], 1e-20), max(x[1], 1e-20), max(x[2], 1e-20)
    total_ion = nHp + nH2p + nH3p
    if total_ion > 1e-20:
        scale = ne / total_ion
        nHp *= scale
        nH2p *= scale
        nH3p *= scale
    return nHp, nH2p, nH3p

# ---------- microwave / power-balance parameters ----------
MW_FREQUENCY_GHZ = 2.45
NE_CUTOFF_CM3 = 1.24e10 * MW_FREQUENCY_GHZ**2   # 2.45 GHz cutoff density, cm^-3
ETA_ABS = 0.03                                  # effective absorbed microwave-power fraction
E_WALL_COEFF = 2.0                              # approximate electron wall-energy coefficient

def estimate_ne(P_mw, Te, nH, nH2, eta_abs=ETA_ABS, return_raw=False):
    """
    Estimate electron density from an absorbed-power balance.

    P_abs / V = ne * L_e, where L_e is the energy-loss rate per electron.

    Units:
    - P_mw: W
    - Te: eV
    - nH, nH2: cm^-3
    - rate coefficients: cm^3/s
    - L_e: eV/s per electron
    - ne: cm^-3
    """
    Te = max(float(Te), 0.1)
    nH = max(float(nH), 0.0)
    nH2 = max(float(nH2), 0.0)

    a = rate_coefficients(Te)

    # Electron-neutral inelastic energy losses, eV/s per electron.
    loss_neutral = (
        nH2 * (a[0]*8.8 + a[3]*15.4 + a[4]*15.4 + a[9]*17.0 + a[10]*30.0 + a[11]*15.0)
        + nH * (a[2]*13.6)
    )

    # Approximate wall-energy loss term using the heavy-particle Bohm-loss timescale.
    u_B = np.sqrt(2 * Te * e / m_i) * 100.0  # cm/s
    tau_i = L / max(u_B, 1e-30)              # s
    epsilon_wall = max(E_WALL_COEFF * Te, 1.0)
    loss_wall = epsilon_wall / max(tau_i, 1e-30)  # eV/s per electron

    loss_per_electron = loss_neutral + loss_wall

    P_abs = eta_abs * P_mw
    power_density = P_abs / V_ECR                   # W/cm^3
    power_density_ev = power_density * 6.241509e18  # eV/(s cm^3)

    ne_raw = power_density_ev / loss_per_electron if loss_per_electron > 1e-30 else 1e10
    ne = max(ne_raw, 1e8)
    ne = min(ne, NE_CUTOFF_CM3)

    if return_raw:
        return ne, ne_raw, loss_neutral, loss_wall
    return ne

def global_model_steady(P_mw, p_gas):
    """全局模型稳态求解器，返回 ne, nHp, nH2p, nH3p, Te (cm^-3, eV)"""
    Te = estimate_Te(p_gas)
    D = estimate_D(p_gas, P_mw)
    T_gas = 400.0
    n_gas_SI = p_gas / (kB * T_gas)
    n_gas = n_gas_SI * 1e-6
    nH = D * n_gas
    nH2 = n_gas - nH
    ne = estimate_ne(P_mw, Te, nH, nH2)
    nHp, nH2p, nH3p = solve_heavy_particle_balance(ne, nH, nH2, Te)
    return ne, nHp, nH2p, nH3p, Te

# ------------------- PyTorch 物理残差函数 -------------------
import torch

def physics_residual_torch(y_pred, P_mw, p_gas):
    """计算PINN物理残差：电离频率 - 损失频率，返回归一化残差平方"""
    ne = y_pred[:, 0]
    Te = torch.clamp(y_pred[:, 4], min=0.1, max=50.0)

    e_coulomb = 1.602e-19
    m_i = 1.67e-27
    kB = 1.38e-23
    T_gas = 400.0
    D = 0.05
    L = 5.0

    u_B = torch.sqrt(2 * Te * e_coulomb / m_i) * 100.0

    alpha_iz_H  = 2.0e-8 * torch.sqrt(Te) * torch.exp(-13.6/Te) / (1.0 + Te/13.6)
    alpha_iz_H2 = 3.0e-8 * torch.sqrt(Te) * torch.exp(-15.4/Te) / (1.0 + Te/15.4)
    alpha_sum = alpha_iz_H + alpha_iz_H2

    n_gas = p_gas * 1e-6 / (kB * T_gas) * 1e-6
    nH2 = n_gas * (1 - D)

    ionization_rate = alpha_sum * nH2
    loss_rate = u_B / L

    residual = (ionization_rate - loss_rate) / (loss_rate + 1e-10)
    return residual ** 2