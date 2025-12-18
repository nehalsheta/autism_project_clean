import torch
import numpy as np
from PIL import Image
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os
import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt

from config import config
from model_builder import create_model

class AutismPredictor:
    def __init__(self, model_path=None):
        """Initialize predictor with trained model"""
        self.device = config.DEVICE
        
        # Load model
        self.model = create_model()
        
        if model_path and os.path.exists(model_path):
            print(f"📂 Loading model from {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if 'state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            print("✅ Model loaded successfully!")
        else:
            # Try to find best model
            best_model = os.path.join(config.SAVE_DIR, 'best_model.pth')
            if os.path.exists(best_model):
                print(f"📂 Loading best model from {best_model}")
                checkpoint = torch.load(best_model, map_location=self.device)
                self.model.load_state_dict(checkpoint['state_dict'])
            else:
                print("⚠️  No trained model found. Using random weights.")
        
        self.model.eval()
        
        # Define transformations
        self.transform = A.Compose([
            A.Resize(*config.IMAGE_SIZE),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2(),
        ])
        
        # Create results directory
        os.makedirs('predictions', exist_ok=True)
    
    def preprocess_image(self, image_path):
        """Preprocess a single image for prediction"""
        # Load image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image from {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            # Assume it's already a numpy array or PIL image
            if isinstance(image_path, Image.Image):
                image = np.array(image_path)
            else:
                image = image_path
        
        # Apply transformations
        augmented = self.transform(image=image)
        image_tensor = augmented['image'].unsqueeze(0)  # Add batch dimension
        
        return image_tensor, image
    
    def predict_single(self, image_path, return_confidence=True):
        """Make prediction for a single image"""
        try:
            # Preprocess
            image_tensor, original_image = self.preprocess_image(image_path)
            image_tensor = image_tensor.to(self.device)
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.softmax(outputs['logits'], dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
            
            # Get confidence scores
            confidence = probabilities[0].cpu().numpy()
            
            result = {
                'predicted_class': config.CLASSES[predicted_class],
                'class_index': predicted_class,
                'confidence': float(confidence[predicted_class]) * 100
            }
            
            if return_confidence:
                for i, class_name in enumerate(config.CLASSES):
                    result[f'{class_name}_confidence'] = float(confidence[i]) * 100
            
            # Get attention visualization if available
            if hasattr(self.model, 'attention'):
                result['attention_map'] = self.get_attention_map(image_tensor, original_image)
            
            return result
        
        except Exception as e:
            print(f"❌ Error during prediction: {e}")
            return {
                'error': str(e),
                'predicted_class': 'Unknown',
                'confidence': 0.0
            }
    
    def predict_batch(self, image_paths):
        """Make predictions for multiple images"""
        results = []
        
        for img_path in image_paths:
            if os.path.exists(img_path):
                result = self.predict_single(img_path)
                result['file'] = os.path.basename(img_path)
                results.append(result)
            else:
                print(f"⚠️  File not found: {img_path}")
        
        # Create DataFrame
        df = pd.DataFrame(results)
        
        # Save to CSV
        csv_path = 'predictions/batch_predictions.csv'
        df.to_csv(csv_path, index=False)
        print(f"📊 Batch predictions saved to {csv_path}")
        
        return df
    
    def get_attention_map(self, image_tensor, original_image):
        """Generate attention heatmap for visualization"""
        try:
            # Register hook to get attention
            attention_maps = []
            
            def hook_fn(module, input, output):
                attention_maps.append(output.cpu())
            
            # Register hook to attention module
            hook_handle = self.model.attention.register_forward_hook(hook_fn)
            
            # Forward pass
            with torch.no_grad():
                _ = self.model(image_tensor)
            
            # Remove hook
            hook_handle.remove()
            
            if attention_maps:
                # Process attention map
                attention_map = attention_maps[0]
                attention_map = attention_map.squeeze().mean(dim=0).numpy()
                
                # Resize to original image size
                attention_map = cv2.resize(attention_map, 
                                         (original_image.shape[1], original_image.shape[0]))
                
                # Normalize
                attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
                
                return attention_map
        
        except:
            return None
    
    def visualize_prediction(self, image_path, save_path=None):
        """Visualize prediction with attention heatmap"""
        # Make prediction
        result = self.predict_single(image_path)
        
        if 'error' in result:
            print(f"Error: {result['error']}")
            return
        
        # Load original image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = image_path
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Prediction results
        axes[1].text(0.1, 0.5, 
                    f"Prediction: {result['predicted_class']}\n"
                    f"Confidence: {result['confidence']:.2f}%\n\n"
                    f"Confidence Scores:\n"
                    f"Autistic: {result.get('Autistic_confidence', 0):.2f}%\n"
                    f"Non-Autistic: {result.get('Non_Autistic_confidence', 0):.2f}%",
                    fontsize=12, transform=axes[1].transAxes)
        axes[1].set_title('Prediction Results')
        axes[1].axis('off')
        
        # Attention heatmap (if available)
        if 'attention_map' in result and result['attention_map'] is not None:
            attention_map = result['attention_map']
            axes[2].imshow(image, alpha=0.7)
            im = axes[2].imshow(attention_map, cmap='jet', alpha=0.5)
            axes[2].set_title('Attention Heatmap')
            axes[2].axis('off')
            plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📊 Visualization saved to {save_path}")
        
        plt.show()
        
        return result

def create_gradio_interface(model_path=None):
    """Create Gradio web interface for predictions"""
    predictor = AutismPredictor(model_path)
    
    def predict_image(image):
        """Gradio prediction function"""
        if image is None:
            return "Please upload an image"
        
        result = predictor.predict_single(image)
        
        if 'error' in result:
            return f"Error: {result['error']}"
        
        # Create output dictionary
        output = {
            "Prediction": result['predicted_class'],
            "Confidence": f"{result['confidence']:.2f}%",
            "Autistic Confidence": f"{result.get('Autistic_confidence', 0):.2f}%",
            "Non-Autistic Confidence": f"{result.get('Non_Autistic_confidence', 0):.2f}%"
        }
        
        # Save visualization
        vis_path = 'predictions/latest_prediction.png'
        predictor.visualize_prediction(image, vis_path)
        
        return output
    
    # Create Gradio interface
    interface = gr.Interface(
        fn=predict_image,
        inputs=gr.Image(type="numpy", label="Upload Eye Image"),
        outputs=gr.JSON(label="Prediction Results"),
        title="🧠 Autism Spectrum Disorder Detection",
        description="Upload an eye image to classify as Autistic or Non-Autistic",
        examples=[
            ["example_images/autistic_example.jpg"],
            ["example_images/non_autistic_example.jpg"]
        ] if os.path.exists("example_images") else None,
        theme="soft"
    )
    
    return interface

def main():
    """Main prediction function with command line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Autism Classification Predictor')
    parser.add_argument('--image', type=str, help='Path to single image for prediction')
    parser.add_argument('--folder', type=str, help='Path to folder of images for batch prediction')
    parser.add_argument('--model', type=str, default='models/best_model.pth', 
                       help='Path to trained model')
    parser.add_argument('--visualize', action='store_true', help='Visualize prediction')
    parser.add_argument('--web', action='store_true', help='Launch web interface')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = AutismPredictor(args.model)
    
    if args.web:
        print("🌐 Launching web interface...")
        interface = create_gradio_interface(args.model)
        interface.launch(share=True)
    
    elif args.image:
        if os.path.exists(args.image):
            print(f"🔍 Predicting: {args.image}")
            
            if args.visualize:
                result = predictor.visualize_prediction(args.image)
            else:
                result = predictor.predict_single(args.image)
                print(f"\n📊 Result:")
                print(f"   Prediction: {result['predicted_class']}")
                print(f"   Confidence: {result['confidence']:.2f}%")
                
                for i, class_name in enumerate(config.CLASSES):
                    print(f"   {class_name}: {result.get(f'{class_name}_confidence', 0):.2f}%")
        else:
            print(f"❌ Image not found: {args.image}")
    
    elif args.folder:
        if os.path.exists(args.folder):
            print(f"📁 Processing folder: {args.folder}")
            
            # Get all images in folder
            image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
            image_paths = [
                os.path.join(args.folder, f) 
                for f in os.listdir(args.folder) 
                if f.lower().endswith(image_extensions)
            ]
            
            if image_paths:
                print(f"📊 Found {len(image_paths)} images")
                results_df = predictor.predict_batch(image_paths)
                
                # Print summary
                print("\n📈 Batch Prediction Summary:")
                print(f"   Total images: {len(results_df)}")
                print(f"   Autistic predictions: {sum(results_df['predicted_class'] == 'Autistic')}")
                print(f"   Non-Autistic predictions: {sum(results_df['predicted_class'] == 'Non_Autistic')}")
            else:
                print("❌ No images found in folder")
        else:
            print(f"❌ Folder not found: {args.folder}")
    
    else:
        print("ℹ️  Usage:")
        print("   Single image: python predict.py --image path/to/image.jpg")
        print("   Batch folder: python predict.py --folder path/to/folder")
        print("   Web interface: python predict.py --web")
        print("   With visualization: python predict.py --image path/to/image.jpg --visualize")

if __name__ == "__main__":
    main()