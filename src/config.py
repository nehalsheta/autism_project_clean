import torch
import os
from pathlib import Path

class Config:
    # Base paths - FIXED FOR YOUR STRUCTURE
    # Important: Use relative paths from where you run the script
    BASE_DIR = Path("Autistic-or-Non_Autistic")  # NOT "AUTISM_REHAB_PROJECT/Autistic-or-Non_Autistic"
    DATA_DIR = BASE_DIR
    CONSOLIDATED_DIR = BASE_DIR / "consolidated"
    TRAIN_DIR = BASE_DIR / "train"
    VALID_DIR = BASE_DIR / "valid"
    TEST_DIR = BASE_DIR / "test"
    
    # Classes
    CLASSES = ['Autistic', 'Non_Autistic']
    NUM_CLASSES = 2
    
    # Training parameters
    BATCH_SIZE = 16  # Smaller for testing
    IMAGE_SIZE = (224, 224)
    EPOCHS = 10  # Reduced for quick testing
   # LEARNING_RATE = 0.001
    LEARNING_RATE = 0.0005  # Try smaller learning rate
    PATIENCE = 5
    
    # Hardware
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 0  # Use 0 for Windows to avoid multiprocessing issues
    
    # Save directories - FIXED PATHS
    SAVE_DIR = Path("models")
    LOG_DIR = Path("logs")
    RESULTS_DIR = Path("results")
    
    # Model settings
    MODEL_NAME = "efficientnet-b0"
    PRETRAINED = True
    DROPOUT_RATE = 0.3
    
    # Training strategy
    USE_WANDB = False  # Disabled to avoid import errors
    SAVE_BEST_ONLY = True
    VALIDATION_FREQ = 1
    
    # Hyperparameters
    WEIGHT_DECAY = 1e-4
    MOMENTUM = 0.9
    GRADIENT_CLIP = 1.0
    
    def __init__(self):
        # Create directories
        self.create_directories()
    
    def create_directories(self):
        """Create necessary directories"""
        os.makedirs(self.SAVE_DIR, exist_ok=True)
        os.makedirs(self.RESULTS_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR, exist_ok=True)

config = Config()