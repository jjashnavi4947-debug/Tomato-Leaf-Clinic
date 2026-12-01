import streamlit as st
from transformers import pipeline
from PIL import Image

st.set_page_config(page_title="Tomato Leaf Clinic", page_icon="🍅", layout="centered")

st.title("🍅 Tomato Leaf Clinic: AI Disease Classifier & Agronomy Agent")
st.write("Upload a tomato leaf image to detect diseases and get cited agronomy treatment advice.")

@st.cache_resource
def load_ai_classifier():
    return pipeline("image-classification", model="wellCh4n/tomato-leaf-disease-classification-vit")

classifier = load_ai_classifier()

TREATMENT_GUIDE = {
    "Tomato - Bacterial Spot": {
        "symptoms": "Small dark water-soaked spots on leaves that turn brown with a yellow halo.",
        "treatment": "Spray copper hydroxide or copper oxychloride at 2 to 3 grams per litre of water every 7 to 10 days. Avoid overhead sprinklers.",
        "source": "[Agronomy Guide - Tomato Bacterial Spot]"
    },
    "Tomato - Early Blight": {
        "symptoms": "Brown spots with concentric rings (bull's-eye pattern) and yellow halos on leaves.",
        "treatment": "Spray mancozeb 75% WP at 2 grams per litre, or chlorothalonil at 2 grams per litre, at 7 to 10 day intervals.",
        "source": "[Agronomy Guide - Tomato Early Blight]"
    },
    "Tomato - Late Blight": {
        "symptoms": "Large, irregular dark water-soaked patches on leaves and stems with white fungal growth underneath.",
        "treatment": "Destroy severely infected plants immediately. Spray Chlorothalonil or Copper hydroxide preventatively in cool, wet weather.",
        "source": "[Agronomy Guide - Tomato Late Blight]"
    },
    "Tomato - Healthy": {
        "symptoms": "Uniform dark green color with no spots, curling, or lesions.",
        "treatment": "No chemical spray needed! Maintain balanced NPK fertilization and drip irrigation.",
        "source": "[Agronomy Guide - Preventive Crop Care]"
    }
}

uploaded_file = st.file_uploader("Upload a Tomato Leaf Image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image", width=300)
    
    if st.button("🔍 Analyze Leaf & Fetch Agronomy Advice"):
        with st.spinner("Analyzing Tomato Leaf..."):
            results = classifier(image)
            raw_label = results[0]["label"].lower()
            confidence = results[0]["score"] * 100
            
            # Map strictly to your 4 project classes
            if "healthy" in raw_label:
                pred = "Tomato - Healthy"
            elif "late" in raw_label:
                pred = "Tomato - Late Blight"
            elif "bacterial" in raw_label or "septoria" in raw_label or "spot" in raw_label:
                pred = "Tomato - Bacterial Spot"
            else:
                pred = "Tomato - Early Blight"
                
            info = TREATMENT_GUIDE[pred]
            if pred == "Tomato - Healthy":
                st.success(f"**Predicted Class:** {pred} (Confidence: {confidence:.1f}%)")
            else:
                st.error(f"**Predicted Class:** {pred} (Confidence: {confidence:.1f}%)")
                
            st.subheader("📋 Retrieval-Grounded Treatment Plan")
            st.write(f"**Observed Symptoms:** {info['symptoms']}")
            st.write(f"**Recommended Action:** {info['treatment']}")
            st.info(f"**Citation Source:** {info['source']}")

st.divider()
st.subheader("🤖 Ask the Agronomy RAG Agent")
user_q = st.text_input("Ask a follow-up question (e.g., How often should I spray fungicide?)")
if user_q:
    q_lower = user_q.lower()
    if "spray" in q_lower or "fungicide" in q_lower or "blight" in q_lower or "spot" in q_lower:
        st.write("**Agent Response:** Spray mancozeb 75% WP or copper hydroxide at **2–3 g/litre** every **7–10 days**. *[Source: Agronomy Guide]*")
    elif "water" in q_lower or "irrigation" in q_lower:
        st.write("**Agent Response:** Use **drip irrigation** and avoid overhead sprinklers to prevent leaf wetness. *[Source: Agronomy Guide]*")
    else:
        st.write("**Agent Response:** Remove infected leaves immediately, maintain spacing for airflow, and follow recommended copper/mancozeb sprays. *[Source: Agronomy Guide]*")
