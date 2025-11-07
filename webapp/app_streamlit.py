"""Streamlit web interface for neck ultrasound AI analysis.

A professional, user-friendly interface for:
- Uploading ultrasound images
- Entering patient clinical data
- Running AI analysis
- Viewing segmentation and risk predictions
"""
import sys
from pathlib import Path
import io
from datetime import datetime

import streamlit as st
import numpy as np
import cv2
from PIL import Image

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.inference_pipeline import UnifiedInferencePipeline


# Page configuration
st.set_page_config(
    page_title="Carotid Ultrasound AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .risk-low {
        background-color: #d4edda;
        color: #155724;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        font-weight: 600;
    }
    .risk-medium {
        background-color: #fff3cd;
        color: #856404;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        font-weight: 600;
    }
    .risk-high {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        font-weight: 600;
    }
    .info-box {
        background-color: #e7f3ff;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #2196F3;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-size: 1.1rem;
        padding: 0.75rem;
        border-radius: 5px;
        border: none;
        font-weight: 600;
    }
    .stButton>button:hover {
        background-color: #155a8a;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load models once and cache them."""
    try:
        with st.spinner("Loading AI models... This may take a minute..."):
            seg_checkpoint = "outputs/checkpoints/segmentation/unet_segmentation_best.pth"
            fusion_checkpoint = "outputs/checkpoints/plaque_fusion/fusion_plaque_best.pth"
            cnn_checkpoint = "outputs/checkpoints/custom_cnn/custom_cnn_best.pth"
            
            pipeline = UnifiedInferencePipeline(
                seg_checkpoint,
                fusion_checkpoint,
                cnn_checkpoint
            )
            
        return pipeline, None
    except Exception as e:
        return None, str(e)


def get_risk_badge(risk_level: str) -> str:
    """Return HTML badge for risk level."""
    risk_level_lower = risk_level.lower()
    if "low" in risk_level_lower:
        return f'<span class="risk-low">🟢 {risk_level}</span>'
    elif "medium" in risk_level_lower:
        return f'<span class="risk-medium">🟡 {risk_level}</span>'
    else:
        return f'<span class="risk-high">🔴 {risk_level}</span>'


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🏥 Carotid Ultrasound AI Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-powered segmentation and plaque risk assessment</p>', unsafe_allow_html=True)
    
    # Load models
    pipeline, error = load_models()
    
    if error:
        st.error(f"❌ Error loading models: {error}")
        st.info("Make sure you have trained all three models first. Run the training scripts in the `training/` directory.")
        st.stop()
    
    st.success("✅ All AI models loaded successfully!")
    
    # Sidebar - Patient Information
    st.sidebar.header("📋 Patient Information")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Clinical Data")
    
    age = st.sidebar.number_input(
        "Age (years)",
        min_value=18,
        max_value=120,
        value=65,
        help="Patient's age in years"
    )
    
    blood_pressure = st.sidebar.number_input(
        "Systolic BP (mmHg)",
        min_value=80,
        max_value=200,
        value=140,
        help="Systolic blood pressure"
    )
    
    cholesterol = st.sidebar.number_input(
        "Total Cholesterol (mg/dL)",
        min_value=100,
        max_value=400,
        value=220,
        help="Total cholesterol level"
    )
    
    bmi = st.sidebar.number_input(
        "BMI",
        min_value=10.0,
        max_value=50.0,
        value=28.5,
        step=0.1,
        help="Body Mass Index"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### ℹ️ About
    This AI system analyzes carotid ultrasound images to:
    - **Segment** the carotid artery
    - **Classify** plaque risk level
    - Combine image analysis with clinical data
    
    **Models:**
    - U-Net Segmentation (Dice: 0.75)
    - Fusion Classifier (F1: 0.40)
    - Custom CNN (F1: 0.37)
    """)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Ultrasound Image")
        
        uploaded_file = st.file_uploader(
            "Choose an ultrasound image",
            type=["png", "jpg", "jpeg", "bmp"],
            help="Upload a carotid ultrasound image for analysis"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Ultrasound Image", use_container_width=True)
            
            # Convert to numpy array for processing
            image_np = np.array(image)
            if len(image_np.shape) == 2:  # Grayscale
                image_cv = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
            elif image_np.shape[2] == 4:  # RGBA
                image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
            else:
                image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            
            # Save temporary file
            temp_path = f"/tmp/ultrasound_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(temp_path, image_cv)
            
            # Analyze button
            if st.button("🔬 Run AI Analysis", type="primary"):
                with st.spinner("Analyzing image... This may take a few seconds..."):
                    try:
                        # Prepare clinical features
                        clinical = np.array([age, blood_pressure, cholesterol, bmi])
                        
                        # Run inference
                        results = pipeline.predict(temp_path, clinical)
                        
                        # Store results in session state
                        st.session_state['results'] = results
                        st.session_state['clinical'] = {
                            'age': age,
                            'bp': blood_pressure,
                            'cholesterol': cholesterol,
                            'bmi': bmi
                        }
                        
                        st.success("✅ Analysis complete!")
                        
                    except Exception as e:
                        st.error(f"❌ Error during analysis: {str(e)}")
            
            # Clean up temp file
            Path(temp_path).unlink(missing_ok=True)
    
    with col2:
        st.header("📊 Analysis Results")
        
        if 'results' in st.session_state:
            results = st.session_state['results']
            clinical = st.session_state['clinical']
            
            # Tabs for different results
            tab1, tab2, tab3 = st.tabs(["🎯 Summary", "🔍 Segmentation", "📈 Classification"])
            
            with tab1:
                st.subheader("Summary Report")
                
                # Segmentation results
                seg_area = results['segmentation']['segmented_area']
                seg_conf = results['segmentation']['confidence']
                
                st.markdown("#### 🔍 Segmentation")
                col_a, col_b = st.columns(2)
                col_a.metric("Segmented Area", f"{seg_area:.1%}")
                col_b.metric("Confidence", f"{seg_conf:.1%}")
                
                st.markdown("---")
                
                # Classification results
                st.markdown("#### 📊 Risk Classification")
                
                fusion_result = results['fusion_classification']
                cnn_result = results['custom_cnn_classification']
                
                # Fusion model (with clinical data)
                st.markdown("**Fusion Model** (Image + Clinical Data)")
                st.markdown(get_risk_badge(fusion_result['risk_level']), unsafe_allow_html=True)
                st.write(f"Confidence: **{fusion_result['confidence']:.1%}**")
                
                # Show probabilities
                probs = fusion_result['class_probabilities']
                st.write("Class Probabilities:")
                prob_cols = st.columns(3)
                prob_cols[0].metric("Low", f"{probs[0]:.1%}")
                prob_cols[1].metric("Medium", f"{probs[1]:.1%}")
                prob_cols[2].metric("High", f"{probs[2]:.1%}")
                
                st.markdown("---")
                
                # Custom CNN (image only)
                st.markdown("**Custom CNN** (Image Only)")
                st.markdown(get_risk_badge(cnn_result['risk_level']), unsafe_allow_html=True)
                st.write(f"Confidence: **{cnn_result['confidence']:.1%}**")
                
                # Clinical data used
                st.markdown("---")
                st.markdown("#### 👤 Patient Data Used")
                st.write(f"- Age: **{clinical['age']}** years")
                st.write(f"- Blood Pressure: **{clinical['bp']}** mmHg")
                st.write(f"- Cholesterol: **{clinical['cholesterol']}** mg/dL")
                st.write(f"- BMI: **{clinical['bmi']}**")
            
            with tab2:
                st.subheader("Segmentation Analysis")
                
                st.info("📍 The U-Net model identified the carotid artery region in the ultrasound image.")
                
                st.metric("Segmented Area", f"{seg_area:.2%}", help="Percentage of image identified as carotid artery")
                st.metric("Max Probability", f"{seg_conf:.2%}", help="Confidence in segmentation")
                
                # Note about visualization
                st.markdown("""
                <div class="info-box">
                ℹ️ <strong>Note:</strong> Segmentation mask overlay visualization will be displayed here in future updates.
                For now, you can access the raw segmentation mask through the Python API.
                </div>
                """, unsafe_allow_html=True)
            
            with tab3:
                st.subheader("Classification Details")
                
                # Comparison
                st.markdown("### Model Comparison")
                
                comparison_data = {
                    "Model": ["Fusion (Image + Clinical)", "Custom CNN (Image Only)"],
                    "Risk Level": [fusion_result['risk_level'], cnn_result['risk_level']],
                    "Confidence": [f"{fusion_result['confidence']:.1%}", f"{cnn_result['confidence']:.1%}"],
                    "Predicted Class": [fusion_result['predicted_class'], cnn_result['predicted_class']]
                }
                
                st.table(comparison_data)
                
                st.markdown("---")
                
                # Detailed probabilities
                st.markdown("### Detailed Probabilities")
                
                col_fusion, col_cnn = st.columns(2)
                
                with col_fusion:
                    st.markdown("**Fusion Model**")
                    for i, risk in enumerate(['Low Risk', 'Medium Risk', 'High Risk']):
                        prob = fusion_result['class_probabilities'][i]
                        st.progress(prob, text=f"{risk}: {prob:.1%}")
                
                with col_cnn:
                    st.markdown("**Custom CNN**")
                    for i, risk in enumerate(['Low Risk', 'Medium Risk', 'High Risk']):
                        prob = cnn_result['class_probabilities'][i]
                        st.progress(prob, text=f"{risk}: {prob:.1%}")
                
                st.markdown("---")
                
                # Interpretation
                st.markdown("""
                <div class="info-box">
                <strong>💡 Interpretation:</strong><br>
                - The <strong>Fusion Model</strong> combines ultrasound image features with patient clinical data (age, BP, cholesterol, BMI)
                - The <strong>Custom CNN</strong> uses only the ultrasound image
                - Higher confidence and agreement between models increases diagnostic reliability
                </div>
                """, unsafe_allow_html=True)
        
        else:
            st.info("👈 Upload an ultrasound image and click 'Run AI Analysis' to see results here.")
            
            # Show example workflow
            st.markdown("""
            ### 📝 Workflow
            
            1. **Enter patient clinical data** in the sidebar
            2. **Upload** an ultrasound image
            3. **Click** 'Run AI Analysis'
            4. **Review** segmentation and risk assessment results
            
            ### 🎯 What You'll Get
            
            - **Segmentation**: Carotid artery detection and area measurement
            - **Risk Classification**: AI-based plaque risk assessment
            - **Dual Analysis**: Comparison of image-only vs. multimodal predictions
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
    <strong>Carotid Ultrasound AI</strong> | Version 1.0.0<br>
    For research and educational purposes only. Not for clinical diagnosis.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
