import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import json
import os
import argparse

class TurmericDiseasePredictor:
    def __init__(self, model_path='models/turmeric_disease_detector.h5', 
                 model_info_path='models/model_info.json'):
        """Initialize the predictor with trained model"""
        self.model_path = model_path
        self.model_info_path = model_info_path
        self.model = None
        self.class_names = None
        self.img_size = None
        
        self.load_model()
    
    def load_model(self):
        """Load the trained model and its information"""
        try:
            # Load model
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"Model loaded successfully from {self.model_path}")
            
            # Load model information
            if os.path.exists(self.model_info_path):
                with open(self.model_info_path, 'r') as f:
                    model_info = json.load(f)
                self.class_names = model_info['class_names']
                self.img_size = tuple(model_info['image_size'])
                print(f"Model info loaded. Classes: {self.class_names}")
            else:
                # Default values if model_info.json doesn't exist
                self.class_names = ['Bacterial_Wilt', 'Healthy', 'Leaf_Blotch', 'Leaf_Spot', 'Rhizome_Rot']
                self.img_size = (224, 224)
                print("Using default class names and image size")
                
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def preprocess_image(self, image_path):
        """Preprocess image for prediction"""
        try:
            # Load and resize image
            img = Image.open(image_path).convert('RGB')
            img = img.resize(self.img_size)
            
            # Convert to numpy array and normalize
            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array.astype(np.float32)
            
            return img_array, img
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            raise
    
    def predict_single(self, image_path, show_image=False):
        """Make prediction on a single image"""
        # Preprocess image
        img_array, original_img = self.preprocess_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        predicted_class = self.class_names[predicted_class_idx]
        
        # Get all class probabilities
        class_probabilities = {
            self.class_names[i]: float(predictions[0][i]) 
            for i in range(len(self.class_names))
        }
        
        result = {
            'image_path': image_path,
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'all_probabilities': class_probabilities
        }
        
        if show_image:
            self.display_prediction(original_img, result)
        
        return result
    
    def display_prediction(self, image, result):
        """Display image with prediction results"""
        plt.figure(figsize=(12, 8))
        
        # Display image
        plt.subplot(1, 2, 1)
        plt.imshow(image)
        plt.axis('off')
        plt.title(f'Input Image\n{os.path.basename(result["image_path"])}')
        
        # Display prediction probabilities
        plt.subplot(1, 2, 2)
        classes = list(result['all_probabilities'].keys())
        probs = list(result['all_probabilities'].values())
        
        colors = ['red' if cls == result['predicted_class'] else 'skyblue' for cls in classes]
        bars = plt.barh(classes, probs, color=colors)
        
        plt.xlabel('Probability')
        plt.title(f'Prediction: {result["predicted_class"]}\nConfidence: {result["confidence"]:.2%}')
        plt.xlim(0, 1)
        
        # Add probability values on bars
        for bar, prob in zip(bars, probs):
            plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{prob:.3f}', va='center')
        
        plt.tight_layout()
        plt.show()
    
    def predict_batch(self, image_folder, save_results=True):
        """Make predictions on all images in a folder"""
        results = []
        
        # Supported image extensions
        supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        
        # Get all image files
        image_files = [f for f in os.listdir(image_folder) 
                      if f.lower().endswith(supported_extensions)]
        
        if not image_files:
            print(f"No supported image files found in {image_folder}")
            return results
        
        print(f"Processing {len(image_files)} images...")
        
        for i, filename in enumerate(image_files):
            image_path = os.path.join(image_folder, filename)
            print(f"Processing {i+1}/{len(image_files)}: {filename}")
            
            try:
                result = self.predict_single(image_path, show_image=False)
                results.append(result)
            except Exception as e:
                print(f"Error processing {filename}: {e}")
        
        if save_results:
            self.save_batch_results(results, image_folder)
        
        return results
    
    def save_batch_results(self, results, folder_path):
        """Save batch prediction results to JSON"""
        output_file = os.path.join(folder_path, 'prediction_results.json')
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved to: {output_file}")
    
    def get_disease_info(self, disease_name):
        """Get information about the predicted disease"""
        disease_info = {
            'Bacterial_Wilt': {
                'description': 'A bacterial disease that causes wilting and yellowing of leaves.',
                'symptoms': 'Wilting, yellowing, stunted growth',
                'treatment': 'Remove infected plants, improve drainage, use copper-based fungicides'
            },
            'Leaf_Blotch': {
                'description': 'A fungal disease causing irregular brown spots on leaves.',
                'symptoms': 'Brown irregular spots, leaf yellowing',
                'treatment': 'Apply fungicides, improve air circulation, avoid overhead watering'
            },
            'Leaf_Spot': {
                'description': 'A fungal disease characterized by circular spots on leaves.',
                'symptoms': 'Circular brown spots with yellow halos',
                'treatment': 'Remove infected leaves, apply fungicides, ensure proper spacing'
            },
            'Rhizome_Rot': {
                'description': 'A disease affecting the rhizome/root system.',
                'symptoms': 'Soft rot of rhizomes, stunted growth, wilting',
                'treatment': 'Improve drainage, remove infected rhizomes, use resistant varieties'
            },
            'Healthy': {
                'description': 'Plant appears healthy with no visible disease symptoms.',
                'symptoms': 'Green healthy leaves, normal growth',
                'treatment': 'Continue normal care and monitoring'
            }
        }
        
        return disease_info.get(disease_name, {
            'description': 'Unknown disease',
            'symptoms': 'Unknown',
            'treatment': 'Consult agricultural expert'
        })

def main():
    parser = argparse.ArgumentParser(description='Turmeric Disease Detection Predictor')
    parser.add_argument('--image', type=str, help='Path to single image for prediction')
    parser.add_argument('--folder', type=str, help='Path to folder containing images')
    parser.add_argument('--model', type=str, default='models/turmeric_disease_detector.h5',
                       help='Path to trained model')
    
    args = parser.parse_args()
    
    # Initialize predictor
    try:
        predictor = TurmericDiseasePredictor(args.model)
    except Exception as e:
        print(f"Failed to initialize predictor: {e}")
        return
    
    if args.image:
        # Single image prediction
        try:
            result = predictor.predict_single(args.image)
            
            print("\n" + "="*50)
            print("PREDICTION RESULTS")
            print("="*50)
            print(f"Image: {result['image_path']}")
            print(f"Predicted Class: {result['predicted_class']}")
            print(f"Confidence: {result['confidence']:.2%}")
            print("\nAll Probabilities:")
            for cls, prob in result['all_probabilities'].items():
                print(f"  {cls}: {prob:.3f}")
            
            # Get disease information
            disease_info = predictor.get_disease_info(result['predicted_class'])
            print(f"\nDisease Information:")
            print(f"Description: {disease_info['description']}")
            print(f"Symptoms: {disease_info['symptoms']}")
            print(f"Treatment: {disease_info['treatment']}")
            
        except Exception as e:
            print(f"Error making prediction: {e}")
    
    elif args.folder:
        # Batch prediction
        try:
            results = predictor.predict_batch(args.folder)
            print(f"\nProcessed {len(results)} images successfully!")
        except Exception as e:
            print(f"Error in batch prediction: {e}")
    
    else:
        print("Please specify either --image or --folder argument")
        print("Example usage:")
        print("  python predict.py --image path/to/image.jpg")
        print("  python predict.py --folder path/to/image/folder")

if __name__ == "__main__":
    main()
