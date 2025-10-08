#!/usr/bin/env python3
"""
🔧 Turmeric Disease Detection - Setup Script
============================================

This script helps set up the turmeric disease detection project by:
- Installing required dependencies
- Verifying the installation
- Checking for dataset availability
- Running basic tests

Usage:
    python setup.py [--install-deps] [--verify] [--test]
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
import importlib.util


def print_banner():
    """Print setup banner."""
    print("="*60)
    print("🔧 TURMERIC DISEASE DETECTION - SETUP")
    print("="*60)
    print("Setting up your plant disease detection environment...")
    print("-"*60)


def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print("❌ Python 3.7 or higher is required!")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} - Compatible!")
    return True


def install_dependencies():
    """Install required Python packages."""
    print("\n📦 Installing dependencies...")
    
    requirements_file = Path("requirements.txt")
    if not requirements_file.exists():
        print("❌ requirements.txt not found!")
        return False
    
    try:
        # Install packages
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("✅ Dependencies installed successfully!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False


def verify_imports():
    """Verify that all required packages can be imported."""
    print("\n🔍 Verifying package imports...")
    
    packages = [
        ("tensorflow", "TensorFlow"),
        ("numpy", "NumPy"), 
        ("matplotlib", "Matplotlib"),
        ("PIL", "Pillow"),
        ("streamlit", "Streamlit"),
        ("sklearn", "Scikit-learn"),
        ("seaborn", "Seaborn"),
        ("pandas", "Pandas")
    ]
    
    failed_imports = []
    
    for package, display_name in packages:
        try:
            importlib.import_module(package)
            print(f"✅ {display_name}")
        except ImportError:
            print(f"❌ {display_name}")
            failed_imports.append(display_name)
    
    if failed_imports:
        print(f"\n⚠️  Failed to import: {', '.join(failed_imports)}")
        print("   Try running: pip install -r requirements.txt")
        return False
    
    print("✅ All packages imported successfully!")
    return True


def check_tensorflow():
    """Check TensorFlow installation and GPU availability."""
    print("\n🤖 Checking TensorFlow setup...")
    
    try:
        import tensorflow as tf
        
        print(f"   TensorFlow version: {tf.__version__}")
        
        # Check for GPU
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"   🚀 GPU devices found: {len(gpus)}")
            for i, gpu in enumerate(gpus):
                print(f"      GPU {i}: {gpu.name}")
        else:
            print("   💻 Running on CPU (GPU not detected)")
        
        return True
        
    except Exception as e:
        print(f"❌ TensorFlow check failed: {e}")
        return False


def check_dataset():
    """Check if the turmeric dataset is available."""
    print("\n📁 Checking dataset availability...")
    
    dataset_path = Path("E:/turmeric_dataset")
    
    if not dataset_path.exists():
        print("⚠️  Dataset not found at E:/turmeric_dataset")
        print("   Please download and extract the turmeric dataset to:")
        print("   E:/turmeric_dataset/")
        print("   Expected structure:")
        print("   turmeric_dataset/")
        print("   ├── Bacterial_Wilt/")
        print("   ├── Healthy/")
        print("   ├── Leaf_Blotch/")
        print("   ├── Leaf_Spot/")
        print("   └── Rhizome_Rot/")
        return False
    
    # Check class directories
    expected_classes = ["Bacterial_Wilt", "Healthy", "Leaf_Blotch", "Leaf_Spot", "Rhizome_Rot"]
    missing_classes = []
    total_images = 0
    
    for class_name in expected_classes:
        class_dir = dataset_path / class_name
        if not class_dir.exists():
            missing_classes.append(class_name)
        else:
            # Count images
            images = (
                list(class_dir.glob("*.jpg")) + 
                list(class_dir.glob("*.jpeg")) + 
                list(class_dir.glob("*.png"))
            )
            total_images += len(images)
            print(f"   {class_name}: {len(images)} images")
    
    if missing_classes:
        print(f"⚠️  Missing class directories: {', '.join(missing_classes)}")
        return False
    
    print(f"✅ Dataset found! Total images: {total_images}")
    return True


def check_models():
    """Check if trained models are available."""
    print("\n🤖 Checking trained models...")
    
    models_dir = Path("models")
    if not models_dir.exists():
        print("⚠️  Models directory not found")
        print("   Run 'python train_model.py' to train a new model")
        return False
    
    model_files = [
        "turmeric_disease_detector.h5",
        "model_info.json"
    ]
    
    missing_files = []
    for model_file in model_files:
        if not (models_dir / model_file).exists():
            missing_files.append(model_file)
        else:
            file_size = (models_dir / model_file).stat().st_size / (1024 * 1024)  # MB
            print(f"   ✅ {model_file} ({file_size:.1f} MB)")
    
    if missing_files:
        print(f"⚠️  Missing model files: {', '.join(missing_files)}")
        print("   Run 'python train_model.py' to train a new model")
        return False
    
    print("✅ Trained models found!")
    return True


def test_prediction():
    """Test the prediction functionality."""
    print("\n🧪 Testing prediction functionality...")
    
    try:
        from predict import TurmericDiseasePredictor
        
        # Initialize predictor
        predictor = TurmericDiseasePredictor()
        print("✅ Prediction module loaded successfully!")
        
        # Check if we can find a test image
        dataset_path = Path("E:/turmeric_dataset")
        if dataset_path.exists():
            for class_name in predictor.class_names:
                class_dir = dataset_path / class_name
                if class_dir.exists():
                    images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
                    if images:
                        test_image = images[0]
                        print(f"   Testing with: {test_image.name}")
                        
                        result = predictor.predict_single(str(test_image))
                        print(f"   🎯 Predicted: {result['predicted_class']}")
                        print(f"   📊 Confidence: {result['confidence']:.2%}")
                        print("✅ Prediction test successful!")
                        return True
        
        print("⚠️  No test images found, but prediction module works")
        return True
        
    except Exception as e:
        print(f"❌ Prediction test failed: {e}")
        return False


def test_streamlit():
    """Test Streamlit app availability."""
    print("\n🌐 Testing Streamlit app...")
    
    streamlit_file = Path("streamlit_app.py")
    if not streamlit_file.exists():
        print("❌ streamlit_app.py not found!")
        return False
    
    try:
        # Check if streamlit command is available
        result = subprocess.run([
            sys.executable, "-m", "streamlit", "--version"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Streamlit is ready!")
            print("   To run the web app:")
            print("   streamlit run streamlit_app.py")
            return True
        else:
            print("❌ Streamlit command not working")
            return False
            
    except Exception as e:
        print(f"❌ Streamlit test failed: {e}")
        return False


def print_summary(results):
    """Print setup summary."""
    print("\n" + "="*60)
    print("📋 SETUP SUMMARY")
    print("="*60)
    
    checks = [
        ("Python Version", results.get('python', False)),
        ("Package Imports", results.get('imports', False)),
        ("TensorFlow", results.get('tensorflow', False)),
        ("Dataset", results.get('dataset', False)),
        ("Trained Models", results.get('models', False)),
        ("Prediction Test", results.get('prediction', False)),
        ("Streamlit App", results.get('streamlit', False))
    ]
    
    passed = 0
    for check_name, status in checks:
        icon = "✅" if status else "❌"
        print(f"{icon} {check_name}")
        if status:
            passed += 1
    
    print(f"\n📊 Status: {passed}/{len(checks)} checks passed")
    
    if passed == len(checks):
        print("🎉 Setup complete! Your system is ready.")
        print("\n🚀 Quick start:")
        print("   • Web interface: streamlit run streamlit_app.py")
        print("   • Command line: python predict.py --image your_image.jpg")
        print("   • Demo: python demo.py")
    else:
        print("⚠️  Some issues need to be resolved.")
        print("   Please check the failed items above.")
    
    print("="*60)


def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description='Set up turmeric disease detection project')
    parser.add_argument('--install-deps', action='store_true', 
                       help='Install required dependencies')
    parser.add_argument('--verify', action='store_true', 
                       help='Verify installation only')
    parser.add_argument('--test', action='store_true', 
                       help='Run functionality tests')
    
    args = parser.parse_args()
    
    # If no specific flags, do everything
    if not any([args.install_deps, args.verify, args.test]):
        args.install_deps = True
        args.verify = True
        args.test = True
    
    print_banner()
    
    results = {}
    
    # Basic checks
    results['python'] = check_python_version()
    
    # Install dependencies if requested
    if args.install_deps:
        install_dependencies()
    
    # Verification checks
    if args.verify:
        results['imports'] = verify_imports()
        results['tensorflow'] = check_tensorflow()
        results['dataset'] = check_dataset()
        results['models'] = check_models()
    
    # Functionality tests
    if args.test:
        results['prediction'] = test_prediction()
        results['streamlit'] = test_streamlit()
    
    # Print summary
    print_summary(results)
    
    # Return appropriate exit code
    all_passed = all(results.values())
    return 0 if all_passed else 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
