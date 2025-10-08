# 🌿 Turmeric Disease Detection Project

An advanced machine learning project for detecting diseases in turmeric plants using deep learning and computer vision. This project uses transfer learning with MobileNetV2 to classify turmeric plant images into different disease categories.

## 📋 Project Overview

This project implements a comprehensive turmeric disease detection system that can identify:
- **Bacterial Wilt** - Bacterial disease causing wilting and yellowing
- **Leaf Blotch** - Fungal disease with irregular brown spots  
- **Leaf Spot** - Fungal disease with circular spots and yellow halos
- **Rhizome Rot** - Root/rhizome rotting disease
- **Healthy** - Normal, disease-free plants

## 🎯 Features

- **Deep Learning Model**: Transfer learning with MobileNetV2 architecture
- **High Accuracy**: Optimized for turmeric disease classification
- **Data Augmentation**: Robust training with image augmentation techniques
- **Web Interface**: User-friendly Streamlit app for easy disease detection
- **Comprehensive Analysis**: Detailed disease information and treatment recommendations
- **Batch Processing**: Process multiple images at once
- **Visualization**: Rich charts and graphs for prediction confidence

## 📁 Project Structure

```
turmeric_disease_detection_project/
│
├── train_model.py          # Main training script
├── predict.py              # Command-line prediction script
├── streamlit_app.py        # Web application interface
├── explore_data.py         # Dataset exploration and analysis
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
│
├── models/                # Trained models directory
│   ├── turmeric_disease_detector.h5
│   ├── best_model.h5
│   ├── fine_tuned_model.h5
│   └── model_info.json
│
└── results/               # Training results and visualizations
    ├── training_history.png
    ├── confusion_matrix.png
    ├── data_exploration.png
    └── dataset_summary.json
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd turmeric_disease_detection_project

# Install required packages
pip install -r requirements.txt
```

### 2. Explore the Dataset

```bash
# Run dataset exploration (optional but recommended)
python explore_data.py
```

### 3. Train the Model

```bash
# Train the deep learning model
python train_model.py
```

This will:
- Load and preprocess the turmeric dataset from `E:\turmeric_dataset`
- Build a MobileNetV2-based model with transfer learning
- Train for 25 epochs with data augmentation
- Fine-tune the model for 10 additional epochs
- Save the trained model and generate performance visualizations

### 4. Make Predictions

#### Command Line Interface:
```bash
# Single image prediction
python predict.py --image path/to/your/image.jpg

# Batch prediction on folder
python predict.py --folder path/to/image/folder
```

#### Web Interface:
```bash
# Launch the Streamlit app
streamlit run streamlit_app.py
```

Then open your browser to `http://localhost:8501` to use the web interface.

## 📊 Model Architecture

The model uses **transfer learning** with the following architecture:

1. **Base Model**: Pre-trained MobileNetV2 (ImageNet weights)
2. **Input Size**: 224×224×3 RGB images
3. **Data Augmentation**: Random flips, rotations, zoom, brightness, and contrast
4. **Global Average Pooling**: Reduces spatial dimensions
5. **Dropout**: 20% dropout for regularization
6. **Dense Layer**: 5 units with softmax activation (one per class)

### Training Strategy:
- **Phase 1**: Freeze base model, train classification head (25 epochs)
- **Phase 2**: Fine-tune top layers of base model (10 epochs)
- **Callbacks**: Early stopping, learning rate reduction, model checkpointing

## 🎯 Model Performance

The model achieves high accuracy through:
- **Transfer Learning**: Leveraging pre-trained ImageNet features
- **Data Augmentation**: Robust training with image transformations
- **Balanced Dataset**: 200 images per class (1,000 total)
- **Fine-tuning**: Two-phase training strategy

## 🖥️ Web Application Features

The Streamlit web app provides:

### Disease Detection Page:
- Drag-and-drop image upload
- Real-time disease prediction
- Confidence scores and probability charts
- Detailed disease information

### About Diseases Page:
- Comprehensive disease encyclopedia
- Symptoms, causes, and treatments
- Prevention recommendations

### How to Use Page:
- Step-by-step usage guide
- Photography tips for best results
- Model information and disclaimers

## 📈 Usage Examples

### Example 1: Single Image Prediction
```python
from predict import TurmericDiseasePredictor

# Initialize predictor
predictor = TurmericDiseasePredictor()

# Make prediction
result = predictor.predict_single('sample_image.jpg')
print(f"Predicted: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Example 2: Disease Information
```python
# Get treatment recommendations
disease_info = predictor.get_disease_info('Leaf_Spot')
print(f"Treatment: {disease_info['treatment']}")
```

## 📋 Dataset Requirements

The project expects the turmeric dataset at `E:\turmeric_dataset` with this structure:

```
turmeric_dataset/
├── Bacterial_Wilt/     # 200 images
├── Healthy/            # 200 images  
├── Leaf_Blotch/        # 200 images
├── Leaf_Spot/          # 200 images
└── Rhizome_Rot/        # 200 images
```

## 🔧 Configuration

Key parameters in `train_model.py`:
- `IMG_SIZE = (224, 224)` - Input image dimensions
- `BATCH_SIZE = 32` - Training batch size
- `EPOCHS = 25` - Initial training epochs
- `FINE_TUNE_EPOCHS = 10` - Fine-tuning epochs

## 📸 Photography Tips

For best prediction results:
- Use clear, well-lit images
- Focus on affected leaf areas
- Maintain appropriate distance (not too close/far)
- Ensure good natural lighting
- Try multiple angles if unsure

## ⚠️ Disclaimer

This tool provides AI-based predictions for **educational and research purposes**. For serious plant health issues, always consult with agricultural experts or plant pathologists for professional diagnosis and treatment recommendations.

## 🤝 Contributing

Contributions are welcome! Please feel free to:
- Report bugs or issues
- Suggest new features
- Improve documentation
- Add more disease classes
- Enhance model performance

## 📄 License

This project is provided for educational and research purposes. Please ensure proper attribution when using or modifying this code.

## 🙏 Acknowledgments

- TensorFlow and Keras teams for deep learning frameworks
- Streamlit for the amazing web app framework
- The agricultural research community for domain knowledge
- Contributors to the turmeric disease dataset

---

**Made with ❤️ for agriculture and technology**
