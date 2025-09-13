import os
import torch
import random
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

DATA_PATH = os.path.join(ROOT_DIR, "data", "LSWMD.pkl")
MODEL_DIR = os.path.join(ROOT_DIR, "saved_models")

LOG_FILENAME = "training_log.png"
ROC_FILENAME = "roc_curve.png"
MODEL_FILENAME = "wafer_cnn_model_best.pth"

MODEL_SAVE_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)
LOG_SAVE_PATH = os.path.join(MODEL_DIR, LOG_FILENAME)
ROC_SAVE_PATH = os.path.join(MODEL_DIR, ROC_FILENAME)

SEED = 42
NUM_EPOCHS = 100
BATCH_SIZE = 32
LR = 1e-3
WD = 1e-2
EARLY_STOP_PATIENCE = 10

def set_seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
