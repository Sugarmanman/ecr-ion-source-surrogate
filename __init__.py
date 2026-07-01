# 物理常数
from scipy.constants import e, m_e, k as kB

# 反应阈值能量 (eV)
E_IZ_H2 = 15.4
E_IZ_H  = 13.6
E_DISS  = 8.8

# 默认腔室参数
V_PLASMA = 1000.0    # cm^3
A_EFF    = 100.0     # cm^2
T_GAS    = 300.0     # K

# 参数范围
P_MW_RANGE = [1, 200]      # W
P_GAS_RANGE = [1e-4, 1e-2]    # Pa

# 文件路径
DATA_DIR = "data/"
DATASET_CSV = DATA_DIR + "dataset.csv"
MODEL_SAVE_PATH = DATA_DIR + "best_model.pth"

# 训练超参数
BATCH_SIZE = 256
EPOCHS = 10000
LR = 1e-3