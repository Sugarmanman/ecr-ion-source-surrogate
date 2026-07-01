import torch
from ode_model.rhs import physics_residual_torch

_norm_params = {}

def set_normalization_params(P_low, P_scale, p_low, p_scale, y_low, y_scale):
    """存储归一化参数供物理损失反归一化"""
    _norm_params['P_low'] = P_low
    _norm_params['P_scale'] = P_scale
    _norm_params['p_low'] = p_low
    _norm_params['p_scale'] = p_scale
    _norm_params['y_low'] = y_low
    _norm_params['y_scale'] = y_scale

def pinn_loss(model, data_batch, collocation_batch=None, lambda_phys=0.1):
    P_data, p_data, t_data, y_true = data_batch
    inputs_data = torch.stack([P_data, p_data, t_data], dim=1)
    y_pred_norm = model(inputs_data)

    loss_data = torch.mean((y_pred_norm - y_true) ** 2)

    if lambda_phys > 0 and _norm_params:
        device = y_pred_norm.device
        y_scale = _norm_params['y_scale'].to(device)
        y_low   = _norm_params['y_low'].to(device)
        P_scale = _norm_params['P_scale'].to(device)
        P_low   = _norm_params['P_low'].to(device)
        p_scale = _norm_params['p_scale'].to(device)
        p_low   = _norm_params['p_low'].to(device)

        y_pred_phys = y_pred_norm * y_scale + y_low
        y_pred_real = torch.exp(y_pred_phys) - 1e-8
        P_real = P_data * P_scale + P_low
        p_real = p_data * p_scale + p_low
        loss_phys = torch.mean(physics_residual_torch(y_pred_real, P_real, p_real))
    else:
        loss_phys = torch.tensor(0.0, device=y_pred_norm.device)

    return loss_data + lambda_phys * loss_phys