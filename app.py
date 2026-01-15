import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
import numpy as np
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="Pneumonia Detection",
    page_icon="🫁",
    layout="centered"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        margin: 20px 0;
    }
    .pneumonia {
        background-color: #ffebee;
        border: 2px solid #ef5350;
    }
    .normal {
        background-color: #e8f5e9;
        border: 2px solid #66bb6a;
    }
    </style>
""", unsafe_allow_html=True)

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# VGG19 CNN Architecture (same as notebook)
class PneumoniaVGG19(nn.Module):
    def __init__(self, num_classes=2, freeze_base=True):
        super(PneumoniaVGG19, self).__init__()
        
        # Load pretrained VGG19
        self.base_model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        
        # Freeze base model layers if specified
        if freeze_base:
            for param in self.base_model.features.parameters():
                param.requires_grad = False
        
        # Get the number of features from VGG19's classifier
        num_features = 512 * 4 * 4
        
        # Replace classifier with custom layers
        self.base_model.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_features, 4608),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(4608, 1152),
            nn.ReLU(),
            nn.Linear(1152, num_classes),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        x = self.base_model.features(x)
        x = self.base_model.classifier(x)
        return x

@st.cache_resource
def load_model():
    """Load the trained model if exists, otherwise return untrained model"""
    model = PneumoniaVGG19(num_classes=2, freeze_base=False).to(device)
    
    # Try different model paths
    model_paths = [
        'model_weights/vgg_unfrozen.pth',
        'model_weights/vgg19_model_02.pth',
        'model_weights/vgg19_model_01.pth',
        'model.pth'
    ]
    
    for model_path in model_paths:
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            return model, True, model_path
    
    model.eval()
    return model, False, None

# Image preprocessing transforms (same as notebook)
def get_transforms():
    return transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def preprocess_image(image):
    """Preprocess the uploaded image for prediction"""
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Apply transforms
    transform = get_transforms()
    img_tensor = transform(image)
    
    # Add batch dimension
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    return img_tensor

def predict_pneumonia(model, image_tensor):
    """Make prediction on the preprocessed image"""
    with torch.no_grad():
        outputs = model(image_tensor)
        # outputs shape: [1, 2] -> [Normal prob, Pneumonia prob]
        probabilities = outputs.cpu().numpy()[0]
        # Return pneumonia probability (index 1)
        return probabilities[1]

# Main app
def main():
    st.markdown('<h1 class="main-header">🫁 Pneumonia Detection</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload a chest X-ray image to detect pneumonia using Deep Learning</p>', unsafe_allow_html=True)
    
    # Load model
    model, model_loaded, model_path = load_model()
    
    # Sidebar information
    with st.sidebar:
        st.header("ℹ️ About")
        st.write("""
        This application uses a **VGG19** Convolutional Neural Network 
        to detect pneumonia from chest X-ray images.
        
        **Model Architecture:**
        - VGG19 pretrained on ImageNet
        - Custom classifier head
        - 2-class output (Normal/Pneumonia)
        
        **Input:** 128x128 RGB chest X-ray image
        
        **Output:** Probability of pneumonia
        """)
        
        st.header("📋 Instructions")
        st.write("""
        1. Upload a chest X-ray image (JPG, PNG, JPEG)
        2. Wait for the model to process
        3. View the prediction results
        """)
        
        st.header("⚠️ Disclaimer")
        st.write("""
        This tool is for educational purposes only. 
        Always consult a healthcare professional for medical diagnosis.
        """)
        
        st.header("🖥️ Device")
        st.write(f"Running on: **{device}**")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a chest X-ray image...",
        type=['jpg', 'jpeg', 'png'],
        help="Upload a chest X-ray image in JPG, JPEG, or PNG format"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📷 Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)
        
        with col2:
            st.subheader("🔬 Preprocessed Image")
            # Show preprocessed image
            processed_display = image.resize((120, 120))
            st.image(processed_display, use_container_width=True)
        
        # Make prediction
        with st.spinner('🔄 Analyzing X-ray image...'):
            processed_image = preprocess_image(image)
            probability = predict_pneumonia(model, processed_image)
        
        # Display results
        st.markdown("---")
        st.subheader("📊 Prediction Results")
        
        # Probability threshold
        threshold = 0.5
        
        if probability >= threshold:
            st.error(f"⚠️ **PNEUMONIA DETECTED**")
            st.markdown(f"""
            <div class="result-box pneumonia">
                <h3 style="color: #c62828; margin: 0;">Pneumonia Probability: {probability*100:.2f}%</h3>
                <p style="margin: 10px 0 0 0;">The model has detected signs of pneumonia in the X-ray image.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.success(f"✅ **NORMAL - No Pneumonia Detected**")
            st.markdown(f"""
            <div class="result-box normal">
                <h3 style="color: #2e7d32; margin: 0;">Pneumonia Probability: {probability*100:.2f}%</h3>
                <p style="margin: 10px 0 0 0;">The X-ray appears to be normal with no signs of pneumonia.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Progress bar visualization
        st.subheader("📈 Confidence Visualization")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Pneumonia Probability", f"{probability*100:.2f}%")
        with col2:
            st.metric("Normal Probability", f"{(1-probability)*100:.2f}%")
        
        # Visual progress bar
        st.progress(probability)
        st.caption("← Normal | Pneumonia →")
        
    else:
        # Show sample information when no image is uploaded
        st.info("👆 Please upload a chest X-ray image to get started")
        
        # Display example images placeholder
        st.markdown("---")
        st.subheader("📚 What to expect")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Normal X-ray:**
            - Clear lung fields
            - No infiltrates or consolidation
            - Normal heart size
            """)
        with col2:
            st.markdown("""
            **Pneumonia X-ray:**
            - Opacities in lung fields
            - Consolidation areas
            - Increased density patterns
            """)

if __name__ == "__main__":
    main()
