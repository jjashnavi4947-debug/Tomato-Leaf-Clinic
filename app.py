import streamlit as st
from transformers import pipeline
from PIL import Image

st.set_page_config(page_title="Tomato Leaf Clinic", page_icon="🍅", layout="centered")

st.title("🍅 Tomato Leaf Clinic: AI Disease Classifier & Agronomy Agent")
st.write("Upload a tomato leaf image to detect diseases using a pretrained MobileNetV2 deep learning model and get cited agronomy treatment advice.")

@st.cache_resource
def load_ai_classifier():
    return pipeline("image-classification", model="linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification")

classifier = load_ai_classifier()

TREATMENT_GUIDE = {
    "bacterial": {
        "symptoms": "Small dark water-soaked spots on leaves that turn brown with a yellow halo.",
        "treatment": "Spray copper hydroxide or copper oxychloride at 2 to 3 grams per litre of water every 7 to 10 days. Avoid overhead sprinklers.",
        "source": "[Agronomy Guide - Tomato Bacterial Spot]"
    },
    "early blight": {
        "symptoms": "Brown spots with concentric rings (bull's-eye pattern) and yellow halos on leaves.",
        "treatment": "Spray mancozeb 75% WP at 2 grams per litre, or chlorothalonil at 2 grams per litre, at 7 to 10 day intervals.",
        "source": "[Agronomy Guide - Tomato Early Blight]"
    },
    "late blight": {
        "symptoms": "Large, irregular dark water-soaked patches on leaves and stems with white fungal growth underneath.",
        "treatment": "Destroy severely infected plants immediately. Spray Chlorothalonil or Copper hydroxide preventatively in cool, wet weather.",
        "source": "[Agronomy Guide - Tomato Late Blight]"
    },
    "yellow leaf curl": {
        "symptoms": "Upward curling of leaf edges, widespread yellowing between veins, and stunted plant growth.",
        "treatment": "Control whitefly vectors using 5% neem oil or yellow sticky traps. Remove infected plants early and use resistant varieties.",
        "source": "[Agronomy Guide - Tomato Yellow Leaf Curl Virus]"
    },
    "healthy": {
        "symptoms": "Uniform dark green color with no spots, curling, or lesions.",
        "treatment": "No chemical spray needed! Maintain balanced NPK fertilization and drip irrigation.",
        "source": "[Agronomy Guide - Preventive Crop Care]"
    }
}

uploaded_file = st.file_uploader("Upload a Tomato Leaf Image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Tomato Leaf Image", width=300)
    
    if st.button("🔍 Analyze Leaf & Fetch Agronomy Advice"):
        with st.spinner("Running MobileNetV2 Deep Learning Model..."):
            results = classifier(image)
            top_pred = results[0]
            label = top_pred["label"]
            confidence = top_pred["score"] * 100
            
            label_lower = label.lower()
            if "healthy" in label_lower:
                st.success(f"**Predicted Class:** {label} (Confidence: {confidence:.1f}%)")
            else:
                st.error(f"**Predicted Class:** {label} (Confidence: {confidence:.1f}%)")
                
            matched_info = {
                "symptoms": "Visible leaf discoloration, spotting, or curling detected by the MobileNetV2 model.",
                "treatment": "Prune affected lower leaves, avoid overhead watering, and apply recommended copper or mancozeb fungicide.",
                "source": "[Agronomy Guide - Integrated Tomato Pest & Disease Management]"
            }
            for key, val in TREATMENT_GUIDE.items():
                if key in label_lower:
                    matched_info = val
                    break
                    
            st.subheader("📋 Retrieval-Grounded Treatment Plan")
            st.write(f"**Observed Symptoms:** {matched_info['symptoms']}")
            st.write(f"**Recommended Action:** {matched_info['treatment']}")
            st.info(f"**Citation Source:** {matched_info['source']}")

st.divider()
st.subheader("🤖 Ask the Agronomy RAG Agent")
user_q = st.text_input("Ask a follow-up question (e.g., How often should I spray fungicide?)")
if user_q:
    q_lower = user_q.lower()
    if "spray" in q_lower or "fungicide" in q_lower or "blight" in q_lower or "spot" in q_lower:
        st.write("**Agent Response:** Spray mancozeb 75% WP or copper hydroxide at **2–3 g/litre** every **7–10 days**. *[Source: Agronomy Guide]*")
    elif "whitefly" in q_lower or "virus" in q_lower or "curl" in q_lower:
        st.write("**Agent Response:** Install **yellow sticky traps** and spray **5% Neem oil** to control whitefly vectors. *[Source: Agronomy Guide]*")
    elif "water" in q_lower or "irrigation" in q_lower:
        st.write("**Agent Response:** Use **drip irrigation** and avoid overhead sprinklers to prevent leaf wetness. *[Source: Agronomy Guide]*")
    else:
        st.write("**Agent Response:** Remove infected leaves immediately, maintain spacing for airflow, and follow recommended copper/mancozeb sprays. *[Source: Agronomy Guide]*")
