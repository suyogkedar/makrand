import streamlit as st
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import os
import time 
import tensorflow as tf

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Turmeric Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- Custom CSS ----------------
st.markdown("""
<style>
    .main-header { font-size: 3rem; color: #2E8B57; text-align: center; margin-bottom: 2rem; }
    .disease-info { background-color: #f0f8ff; padding: 1rem; border-radius: 10px; margin: 1rem 0; }
    .healthy-result { background-color: #e6ffe6; padding: 1rem; border-radius: 10px; border-left: 5px solid #00cc00; }
    .disease-result { background-color: #ffe6e6; padding: 1rem; border-radius: 10px; border-left: 5px solid #cc0000; }
</style>
""", unsafe_allow_html=True)

# ---------------- Predictor Class ----------------
class StreamlitTurmericPredictor:
    def __init__(self):
        self.model = None
        self.class_names = ['Bacterial_Wilt', 'Healthy', 'Leaf_Blotch', 'Leaf_Spot', 'Rhizome_Rot']
        self.img_size = (224, 224)
        self.disease_info = {
            'Bacterial_Wilt': {'description': 'A bacterial disease that causes wilting and yellowing of leaves.',
                               'symptoms': 'Wilting, yellowing, stunted growth, brown streaks in vascular tissue',
                               'causes': 'Bacterial infection through wounds or natural openings',
                               'treatment': 'Remove infected plants, improve drainage, use copper-based bactericides',
                               'prevention': 'Avoid overwatering, ensure good drainage, use disease-free planting material'},
            'Leaf_Blotch': {'description': 'A fungal disease causing irregular brown spots and blotches on leaves.',
                            'symptoms': 'Brown irregular spots, leaf yellowing, premature leaf drop',
                            'causes': 'Fungal pathogen favored by high humidity and poor air circulation',
                            'treatment': 'Apply fungicides, remove infected leaves, improve air circulation',
                            'prevention': 'Avoid overhead watering, ensure proper plant spacing, regular monitoring'},
            'Leaf_Spot': {'description': 'A fungal disease characterized by circular spots on leaves.',
                          'symptoms': 'Circular brown spots with yellow halos, leaf yellowing',
                          'causes': 'Fungal infection spread by water splash and wind',
                          'treatment': 'Remove infected leaves, apply systemic fungicides, improve sanitation',
                          'prevention': 'Water at soil level, remove plant debris, ensure proper spacing'},
            'Rhizome_Rot': {'description': 'A serious disease affecting the rhizome/root system.',
                            'symptoms': 'Soft rot of rhizomes, stunted growth, wilting, yellowing',
                            'causes': 'Soil-borne fungi in waterlogged or poorly drained soils',
                            'treatment': 'Improve drainage, remove infected rhizomes, soil sterilization',
                            'prevention': 'Ensure well-drained soil, avoid overwatering, crop rotation'},
            'Healthy': {'description': 'Plant appears healthy with no visible disease symptoms.',
                        'symptoms': 'Green healthy leaves, normal growth pattern, no spots or discoloration',
                        'causes': 'Good growing conditions and proper plant care',
                        'treatment': 'Continue normal care and monitoring practices',
                        'prevention': 'Maintain good cultural practices, regular monitoring, proper nutrition'}
        }

    @st.cache_resource
    def load_model(_self):
        """Load trained model with CPU only setup"""
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # force CPU
            os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
            import tensorflow as tf
            try:
                tf.config.set_visible_devices([], 'GPU')
            except Exception:
                pass
            tf.compat.v1.reset_default_graph()  # ✅ Correct version
            print("Loading model...")
            model_path = 'models/best_model.h5'
            if os.path.exists(model_path):
                custom_objects = {'TFOpLambda': tf.keras.layers.Lambda}
                model = tf.keras.models.load_model(model_path, custom_objects=custom_objects, compile=False)
                return model
            else:
                return None
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None

    def preprocess_image(self, image):
        """Preprocess image for prediction"""
        try:
            img = image.resize(self.img_size)
            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
            return img_array
        except Exception as e:
            st.error(f"Error preprocessing image: {e}")
            return None

    def predict(self, image):
        """Make prediction"""
        if self.model is None:
            self.model = self.load_model()
        if self.model is None:
            return None

        img_array = self.preprocess_image(image)
        if img_array is None:
            return None

        try:
            predictions = self.model.predict(img_array, verbose=0)
            idx = np.argmax(predictions[0])
            predicted_class = self.class_names[idx]
            confidence = float(predictions[0][idx])
            all_probs = {self.class_names[i]: float(predictions[0][i]) for i in range(len(self.class_names))}
            return {'predicted_class': predicted_class, 'confidence': confidence, 'all_probabilities': all_probs}
        except Exception as e:
            st.error(f"Error making prediction: {e}")
            return None

# ---------------- Main App ----------------
def main():
    predictor = StreamlitTurmericPredictor()
    st.markdown('<h1 class="main-header">🌿 Turmeric Disease Detection System</h1>', unsafe_allow_html=True)

    st.sidebar.header("Navigation")
    page = st.sidebar.selectbox("Choose a page", ["Disease Detection", "About Diseases", "How to Use"])

    if page == "Disease Detection":
        detection_page(predictor)
    elif page == "About Diseases":
        about_diseases_page(predictor)
    else:
        how_to_use_page()

# ---------------- Detection Page ----------------
def detection_page(predictor):
    st.header("Upload Turmeric Plant Image for Disease Detection")
    uploaded_file = st.file_uploader("Choose an image file", type=['png','jpg','jpeg'])
    
    if uploaded_file:
        image = Image.open(uploaded_file).convert('RGB')
        col1, col2 = st.columns([1,1])
        
        with col1:
            st.subheader("Uploaded Image")
            # ✅ Fixed deprecated argument
            st.image(image, caption="Your uploaded image", width='stretch')
        
        with col2:
            st.subheader("Analysis Results")
            
            # Progress bar + spinner
            with st.spinner("Analyzing image..."):
                progress_text = st.empty()
                progress_bar = st.progress(0)
                for i in range(0, 100, 20):
                    progress_text.text(f"Processing... {i+20}%")
                    progress_bar.progress(i+20)
                    time.sleep(0.2)
                result = predictor.predict(image)
            progress_bar.empty()
            progress_text.empty()

            if result:
                predicted_class = result['predicted_class']
                confidence = result['confidence']

                # Result display
                if predicted_class == 'Healthy':
                    st.markdown(f'''
                    <div class="healthy-result">
                        <h3>✅ {predicted_class}</h3>
                        <p><strong>Confidence:</strong> {confidence:.1%}</p>
                        <p>Your turmeric plant appears healthy!</p>
                    </div>
                    ''', unsafe_allow_html=True)
                else:
                    st.markdown(f'''
                    <div class="disease-result">
                        <h3>⚠️ {predicted_class}</h3>
                        <p><strong>Confidence:</strong> {confidence:.1%}</p>
                        <p>Disease detected in your turmeric plant.</p>
                    </div>
                    ''', unsafe_allow_html=True)

                # Prediction probabilities chart
                st.subheader("Prediction Probabilities")
                classes = list(result['all_probabilities'].keys())
                probs = list(result['all_probabilities'].values())
                colors = ['#ff4444' if cls==predicted_class else '#4444ff' for cls in classes]
                
                fig = go.Figure(go.Bar(
                    y=classes,
                    x=probs,
                    orientation='h',
                    marker_color=colors,
                    text=[f'{p:.1%}' for p in probs],
                    textposition='auto'
                ))
                fig.update_layout(
                    title="Disease Classification Probabilities",
                    xaxis_title="Probability",
                    yaxis_title="Disease Class",
                    height=400,
                    showlegend=False
                )
                # ✅ Fixed deprecated argument
                st.plotly_chart(fig, width='stretch')

                # Disease info
                st.subheader("Disease Information")
                info = predictor.disease_info.get(predicted_class, {})
                if info:
                    st.markdown(f'''
                    <div class="disease-info">
                        <h4>Description</h4><p>{info.get('description','N/A')}</p>
                        <h4>Symptoms</h4><p>{info.get('symptoms','N/A')}</p>
                        <h4>Causes</h4><p>{info.get('causes','N/A')}</p>
                        <h4>Treatment</h4><p>{info.get('treatment','N/A')}</p>
                        <h4>Prevention</h4><p>{info.get('prevention','N/A')}</p>
                    </div>
                    ''', unsafe_allow_html=True)
            else:
                st.error("Failed to analyze the image. Please try again.")

# ---------------- About Diseases ----------------
def about_diseases_page(predictor):
    st.header("About Turmeric Diseases")
    st.markdown("Learn about common diseases that affect turmeric plants and how to identify them.")
    for disease, info in predictor.disease_info.items():
        with st.expander(f"🔍 {disease.replace('_',' ')}"):
            st.markdown(f"**Description:** {info.get('description','N/A')}")
            st.markdown(f"**Symptoms:** {info.get('symptoms','N/A')}")
            st.markdown(f"**Causes:** {info.get('causes','N/A')}")
            st.markdown(f"**Treatment:** {info.get('treatment','N/A')}")
            st.markdown(f"**Prevention:** {info.get('prevention','N/A')}")
            if disease=='Healthy':
                st.success("✅ Healthy Plant")
            else:
                st.warning("⚠️ Disease Alert")

# ---------------- How to Use ----------------
def how_to_use_page():
    st.header("How to Use This System")
    st.markdown("""
### Step-by-Step Guide:

1. Navigate to Disease Detection in sidebar  
2. Upload a clear photo of turmeric leaves (PNG, JPG, JPEG)  
3. View Results: Predicted disease + confidence + probabilities  
4. Read Disease Info: Symptoms, causes, treatment, prevention  

### Tips for Best Results:
- Use clear, well-lit photos  
- Focus on affected leaf areas  
- Take multiple angles if unsure  

### About the Model:
- Deep learning (MobileNetV2)  
- 5 classes: Bacterial Wilt, Leaf Blotch, Leaf Spot, Rhizome Rot, Healthy  
- Trained on 1,000 turmeric images  

### Disclaimer:
AI-based predictions for educational purposes. For serious plant health issues, consult experts.
""")

# ---------------- Run App ----------------
if __name__ == "__main__":
    main()
