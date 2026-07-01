import numpy as np

def K_iz_H2(Te):
    """H2 电离速率系数 (cm^3/s)"""
    return 3.0e-8 * Te**0.5 * np.exp(-15.4/Te) / (15.4 + Te)

def K_iz_H(Te):
    """H 电离速率系数"""
    return 2.0e-8 * Te**0.5 * np.exp(-13.6/Te) / (13.6 + Te)

def K_diss(Te):
    """H2 离解速率系数"""
    return 4.0e-9 * np.exp(-8.8/Te)

def K_im():
    """H2+ + H2 -> H3+ + H 速率系数 (常数)"""
    return 2.1e-9

def K_cx():
    """电荷交换 H+ + H2 -> H2+ + H"""
    return 6.4e-10