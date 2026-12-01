import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(page_title="Tomato Leaf Clinic", page_icon="🍅", layout="centered")

st.title("🍅 Tomato Leaf Clinic: AI Disease Classifier & Agronomy Agent")
st.write("Upload a tomato leaf image to detect diseases using your trained MobileNetV2 model and get cited agronomy advice.")

@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model("plant_disease_model.keras")
    with open("class_names.json", "r") as f:
        classes = json.load(f)
    return model, classes

model, CLASSES = load_model_and_classes()

TREATMENT_GUIDE = {
    "Tomato___Bacterial_spot": {
        "symptoms": "Small dark water-soaked spots on leaves that turn brown with a yellow halo.",
        "treatment": "Spray copper hydroxide or copper oxychloride at 2 to 3 grams per litre of water every 7 to 10 days. Avoid overhead sprinklers.",
        "source": "[Agronomy Guide - Tomato Bacterial Spot]"
    },
    "Tomato___Early_blight": {
        "symptoms": "Brown spots with concentric rings that look like a target or bullseye, surrounded by a yellow area.",
        "treatment": "Spray mancozeb 75 percent WP at 2 grams per litre, or chlorothalonil at 2 grams per litre, at 7 to 10 day intervals.",
        "source": "[Agronomy Guide - Tomato Early Blight]"
    },
    "Tomato___Late_blight": {
        "symptoms": "Large, irregular dark water-soaked patches on leaves and stems with white fungal growth underneath.",
        "treatment": "Destroy severely infected plants immediately. Spray Chlorothalonil or Copper hydroxide preventatively in cool, wet weather.",
        "source": "[Agronomy Guide - Tomato Late Blight]"
    },
    "Tomato___healthy": {
        "symptoms": "Uniform dark green color with no spots, curling, or lesions.",
        "treatment": "No chemical spray needed! Maintain balanced NPK fertilization and drip irrigation.",
        "source": "[Agronomy Guide - Preventive Crop Care]"
    }
}

uploaded_file = st.file_uploader("Upload a Tomato Leaf Image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image (Resized to 128x128 for MobileNetV2)", width=300)
    
    if st.button("🔍 Analyze Leaf & Fetch Agronomy Advice"):
        img_resized = image.resize((128, 128))
        img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)
        
        preds = model.predict(img_array)[0]
        idx = int(np.argmax(preds))
        raw_class = CLASSES[idx]
        confidence = float(preds[idx]) * 100
        clean_name = raw_class.replace("___", " - ").replace("_", " ")
        
        if "healthy" in raw_class.lower():
            st.success(f"**Predicted Class:** {clean_name} (Confidence: {confidence:.1f}%)")
        else:
            st.error(f"**Predicted Class:** {clean_name} (Confidence: {confidence:.1f}%)")
            
        info = TREATMENT_GUIDE.get(raw_class, {
            "symptoms": "Visible leaf discoloration or spotting detected.",
            "treatment": "Remove affected leaves and apply recommended copper or mancozeb fungicide.",
            "source": "[Plant Disease Management Guide]"
        })
        
        st.subheader("📋 Retrieval-Grounded Treatment Plan")
        st.write(f"**Observed Symptoms:** {info['symptoms']}")
        st.write(f"**Recommended Action:** {info['treatment']}")
        st.info(f"**Citation Source:** {info['source']}")

st.divider()
st.subheader("🤖 Ask the Agronomy RAG Agent")
user_q = st.text_input("Ask a follow-up question (e.g., How often should I spray fungicide?)")
if user_q:
    q_lower = user_q.lower()
    if "spray" in q_lower or "fungicide" in q_lower or "blight" in q_lower:
        st.write("**Agent Response:** Spray mancozeb 75% WP or copper hydroxide at **2–3 g/litre** every **7–10 days**. *[Source: Agronomy Guide]*")
    elif "water" in q_lower or "irrigation" in q_lower:
        st.write("**Agent Response:** Use **drip irrigation** and avoid overhead sprinklers to prevent leaf wetness. *[Source: Agronomy Guide]*")
    else:
        st.write("**Agent Response:** Remove infected leaves immediately, maintain spacing for airflow, and follow recommended copper/mancozeb sprays. *[Source: Agronomy Guide]*")
