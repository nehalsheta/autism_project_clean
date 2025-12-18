# test_config.py
import sys
sys.path.insert(0, 'src')

from config import config
print("✅ Config loaded successfully")
print(f"Model name: {config.MODEL_NAME}")
print(f"Classes: {config.CLASSES}")