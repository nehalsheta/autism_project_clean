# test_imports.py
import sys
sys.path.insert(0, 'src')

try:
    from config import config
    print("✅ config imported")
    
    from utils import EarlyStopping
    print("✅ utils imported")
    
    from data_loader import get_dataloaders
    print("✅ data_loader imported")
    
    from model_builder import create_model
    print("✅ model_builder imported")
    
    print("\n✅ All imports successful!")
    
except ImportError as e:
    print(f"❌ Import error: {e}")