import os
import shutil
import random
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import cv2

from config import config

class DataPreprocessor:
    def __init__(self):
        self.config = config
        self.create_directories()
    
    def create_directories(self):
        """Create necessary directories"""
        dirs = [
            config.DATA_DIR,
            config.TRAIN_DIR,
            config.VALID_DIR,
            config.TEST_DIR,
            config.SAVE_DIR,
            config.RESULTS_DIR,
            config.LOG_DIR
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
            
        # Create class directories
        for dataset in ['train', 'valid', 'test']:
            dataset_path = os.path.join(config.DATA_DIR, dataset)
            for cls in config.CLASSES:
                os.makedirs(os.path.join(dataset_path, cls), exist_ok=True)
    
    def analyze_dataset(self):
        """Analyze dataset distribution"""
        print("🔍 Analyzing dataset distribution...")
        
        dataset_info = {}
        for dataset in ['consolidated', 'train', 'valid', 'test']:
            dataset_path = os.path.join(self.config.DATA_DIR, dataset)
            if os.path.exists(dataset_path):
                dataset_info[dataset] = {}
                print(f"\n📂 {dataset.upper()}:")
                for cls in self.config.CLASSES:
                    cls_path = os.path.join(dataset_path, cls)
                    if os.path.exists(cls_path):
                        image_files = [f for f in os.listdir(cls_path) 
                                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                        num_images = len(image_files)
                        dataset_info[dataset][cls] = num_images
                        print(f"   {cls}: {num_images} images")
        
        return dataset_info
    
    def check_image_quality(self):
        """Check image quality and remove corrupted files"""
        print("\n🔍 Checking image quality...")
        corrupted_files = []
        
        for root, dirs, files in os.walk(self.config.DATA_DIR):
            for file in tqdm(files, desc="Checking images"):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(root, file)
                    try:
                        # Try opening with PIL
                        with Image.open(img_path) as img:
                            img.verify()
                        
                        # Try opening with OpenCV
                        img_cv = cv2.imread(img_path)
                        if img_cv is None:
                            raise ValueError("OpenCV cannot read image")
                            
                    except Exception as e:
                        corrupted_files.append((img_path, str(e)))
                        print(f"⚠️  Corrupted: {img_path} - Error: {e}")
        
        if corrupted_files:
            print(f"⚠️  Found {len(corrupted_files)} corrupted images")
            # Remove corrupted files
            for img_path, error in corrupted_files:
                os.remove(img_path)
                print(f"🗑️  Removed: {img_path}")
        else:
            print("✅ All images are valid")
        
        return corrupted_files
    
    def create_train_val_test_split(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """Create train/validation/test split from consolidated data"""
        print("\n📊 Creating dataset splits...")
        
        # Validate ratios
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001, "Ratios must sum to 1"
        
        # Collect all images
        all_images_by_class = {cls: [] for cls in self.config.CLASSES}
        
        for cls in self.config.CLASSES:
            cls_path = os.path.join(self.config.CONSOLIDATED_DIR, cls)
            if os.path.exists(cls_path):
                images = [os.path.join(cls_path, f) for f in os.listdir(cls_path) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                all_images_by_class[cls] = images
                print(f"   {cls}: {len(images)} images")
        
        # Split each class separately
        for cls in self.config.CLASSES:
            images = all_images_by_class[cls]
            if not images:
                continue
                
            # Shuffle images
            random.shuffle(images)
            
            # Calculate split sizes
            n_total = len(images)
            n_train = int(n_total * train_ratio)
            n_val = int(n_total * val_ratio)
            
            # Split
            train_images = images[:n_train]
            val_images = images[n_train:n_train + n_val]
            test_images = images[n_train + n_val:]
            
            # Copy to respective directories
            self._copy_images_to_folder(train_images, cls, 'train')
            self._copy_images_to_folder(val_images, cls, 'valid')
            self._copy_images_to_folder(test_images, cls, 'test')
            
            print(f"   {cls} split: Train={len(train_images)}, Val={len(val_images)}, Test={len(test_images)}")
    
    def _copy_images_to_folder(self, images, class_name, folder_name):
        """Copy images to target folder"""
        dest_dir = os.path.join(self.config.DATA_DIR, folder_name, class_name)
        
        for img_path in tqdm(images, desc=f"Copying {class_name} to {folder_name}"):
            dest_path = os.path.join(dest_dir, os.path.basename(img_path))
            if not os.path.exists(dest_path):
                shutil.copy2(img_path, dest_path)
    
    def balance_dataset(self):
        """Balance dataset using oversampling"""
        print("\n⚖️  Balancing dataset...")
        
        for dataset in ['train']:  # Only balance training set
            dataset_path = os.path.join(self.config.DATA_DIR, dataset)
            class_counts = {}
            
            # Count images per class
            for cls in self.config.CLASSES:
                cls_path = os.path.join(dataset_path, cls)
                if os.path.exists(cls_path):
                    images = [f for f in os.listdir(cls_path) 
                             if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    class_counts[cls] = len(images)
            
            if len(set(class_counts.values())) > 1:
                print(f"   Dataset {dataset} is imbalanced: {class_counts}")
                
                # Find max count
                max_count = max(class_counts.values())
                
                # Oversample minority classes
                for cls, count in class_counts.items():
                    if count < max_count:
                        self._oversample_class(dataset_path, cls, max_count - count)
    
    def _oversample_class(self, dataset_path, class_name, num_to_add):
        """Oversample a specific class"""
        cls_path = os.path.join(dataset_path, class_name)
        images = [f for f in os.listdir(cls_path) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Apply augmentation when copying
        for i in range(num_to_add):
            src_image = random.choice(images)
            src_path = os.path.join(cls_path, src_image)
            
            # Create new filename
            base_name, ext = os.path.splitext(src_image)
            new_name = f"{base_name}_aug_{i}{ext}"
            dest_path = os.path.join(cls_path, new_name)
            
            # Apply simple augmentation (random flip)
            img = cv2.imread(src_path)
            
            # Random horizontal flip
            if random.random() > 0.5:
                img = cv2.flip(img, 1)
            
            # Random brightness adjustment
            if random.random() > 0.5:
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                hsv[:,:,2] = hsv[:,:,2] * random.uniform(0.8, 1.2)
                hsv[:,:,2] = np.clip(hsv[:,:,2], 0, 255)
                img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            
            # Save augmented image
            cv2.imwrite(dest_path, img)
        
        print(f"   Added {num_to_add} augmented images to {class_name}")

    def preprocess_all(self):
        """Run complete preprocessing pipeline"""
        print("🚀 Starting complete preprocessing pipeline...")
        print("=" * 50)
        
        # Step 1: Check image quality
        corrupted = self.check_image_quality()
        
        # Step 2: Analyze dataset
        dataset_info = self.analyze_dataset()
        
        # Step 3: Create splits (if consolidated exists)
        if os.path.exists(self.config.CONSOLIDATED_DIR):
            self.create_train_val_test_split()
        else:
            print("⚠️  Consolidated directory not found, skipping split creation")
        
        # Step 4: Balance dataset
        self.balance_dataset()
        
        # Step 5: Final analysis
        print("\n✅ Preprocessing completed!")
        final_info = self.analyze_dataset()
        
        return final_info