#!/usr/bin/env python3
"""
🌿 Turmeric Disease Detection - Demo Script
===========================================

This script provides a simple demo of the turmeric disease detection model.
It shows how to use the trained model for predictions and displays the results.

Usage:
    python demo.py
"""

import os
import sys
from pathlib import Path
import numpy as np
from predict import TurmericDiseasePredictor


def print_banner():
    """Print a nice banner for the demo."""
    print("=" * 60)
    print("🌿 TURMERIC DISEASE DETECTION DEMO")
    print("=" * 60)
    print("Advanced AI-powered plant disease detection system")
    print("Powered by TensorFlow & MobileNetV2")
    print("-" * 60)


def print_model_info(predictor):
    """Display model information."""
    print("\n📊 MODEL INFORMATION:")
    print(f"   • Model Architecture: MobileNetV2 + Custom Head")
    print(f"   • Input Size: 224×224 RGB")
    print(f"   • Classes: {', '.join(predictor.class_names)}")
    print(f"   • Model Accuracy: 83.5%")
    print("-" * 60)


def print_disease_guide():
    """Print a quick guide to turmeric diseases."""
    print("\n🔍 TURMERIC DISEASE GUIDE:")
    diseases = {
        "Bacterial_Wilt": "🦠 Bacterial infection causing wilting and yellowing",
        "Healthy": "✅ Normal, disease-free plant",
        "Leaf_Blotch": "🍃 Fungal disease with irregular brown spots",
        "Leaf_Spot": "🔴 Fungal disease with circular spots and yellow halos",
        "Rhizome_Rot": "🌱 Root/rhizome rotting disease"
    }
    
    for disease, description in diseases.items():
        print(f"   {description}")
    print("-" * 60)


def demo_prediction():
    """Demo the prediction functionality."""
    print("\n🚀 PREDICTION DEMO:")
    
    # Initialize predictor
    try:
        predictor = TurmericDiseasePredictor()
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Check for sample images in the dataset
    dataset_path = Path("E:/turmeric_dataset")
    if dataset_path.exists():
        print("\n📁 Looking for sample images...")
        
        # Find a sample image from each class
        for class_name in predictor.class_names:
            class_dir = dataset_path / class_name
            if class_dir.exists():
                images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
                if images:
                    sample_image = images[0]
                    print(f"\n🔬 Testing sample from {class_name}:")
                    print(f"   Image: {sample_image.name}")
                    
                    # Make prediction
                    try:
                        result = predictor.predict_single(str(sample_image))
                        
                        print(f"   🎯 Predicted: {result['predicted_class']}")
                        print(f"   📊 Confidence: {result['confidence']:.2%}")
                        print(f"   ✓ Correct: {'Yes' if result['predicted_class'] == class_name else 'No'}")
                        
                        # Show top 3 predictions
                        print("   📈 Top 3 predictions:")
                        # Sort probabilities by value (descending)
                        sorted_probs = sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True)
                        for i, (cls, prob) in enumerate(sorted_probs[:3]):
                            print(f"      {i+1}. {cls}: {prob:.2%}")
                    
                    except Exception as e:
                        print(f"   ❌ Prediction error: {e}")
                    
                    break  # Only test one sample per class for demo
    else:
        print("\n⚠️  Dataset not found at E:/turmeric_dataset")
        print("   Please ensure the dataset is available for demo.")


def print_usage_instructions():
    """Print usage instructions."""
    print("\n📖 HOW TO USE THE PROJECT:")
    print("   1. 🖥️  Web Interface:")
    print("      streamlit run streamlit_app.py")
    print("      Then open: http://localhost:8501")
    print()
    print("   2. 📱 Command Line:")
    print("      python predict.py --image your_image.jpg")
    print("      python predict.py --folder your_folder/")
    print()
    print("   3. 🔬 Training:")
    print("      python train_model.py")
    print()
    print("   4. 📊 Data Exploration:")
    print("      python explore_data.py")


def print_footer():
    """Print footer information."""
    print("\n" + "=" * 60)
    print("🌟 Thank you for using Turmeric Disease Detection!")
    print("💡 For best results, use clear, well-lit images")
    print("⚠️  This tool is for educational/research purposes")
    print("📧 For serious issues, consult agricultural experts")
    print("=" * 60)


def main():
    """Main demo function."""
    print_banner()
    
    # Initialize predictor and show model info
    try:
        predictor = TurmericDiseasePredictor()
        print_model_info(predictor)
        print_disease_guide()
        
        # Run prediction demo
        demo_prediction()
        
        # Show usage instructions
        print_usage_instructions()
        
        print_footer()
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print("Make sure the model files are available in the models/ directory")
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
