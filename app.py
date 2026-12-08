import streamlit as st
from PIL import Image
from transformers import pipeline
from gtts import gTTS
import speech_recognition as sr
import io

st.set_page_config(page_title="Tomato Leaf Clinic", page_icon="🍅")
st.title("🍅 Tomato Leaf Clinic — Voice & Multilingual AI")

LANGS = {
    "English": ("en", "en-IN"),
    "Telugu": ("te", "te-IN"),
    "Hindi": ("hi", "hi-IN"),
    "Tamil": ("ta", "ta-IN"),
    "Kannada": ("kn", "kn-IN"),
}

KB_TE = {
    "healthy": ("ఈ మొక్క ఆరోగ్యంగా ఉంది, ఏ రోగమూ లేదు.", "మందు అవసరం లేదు, రోజూ నీళ్లు పోసుకుంటే చాలు."),
    "disease": ("ఈ ఆకుకు తెగులు సోకింది.", "మంకోజెబ్ మందును లీటరు నీటికి 2 గ్రాములు కలిపి 7 రోజులకు ఒకసారి 2 సార్లు పిచికారీ చేయాలి.")
}

@st.cache_resource
def load_model():
    return pipeline("image-classification", model="wellCh4n/tomato-leaf-disease-classification-resnet50")

def speak_audio(txt, code):
    fp = io.BytesIO()
    gTTS(text=txt, lang=code).write_to_fp(fp)
    st.audio(fp.getvalue(), format="audio/mp3")

img_file = st.file_uploader("1. Upload tomato leaf photo:", type=["jpg", "jpeg", "png"])
choice = st.radio("Select Language:", list(LANGS.keys()), horizontal=True)
code, locale = LANGS[choice]

status = "disease"
if img_file:
    img = Image.open(img_file).convert("RGB")
    st.image(img, width=280)
    res = load_model()(img)[0]
    label = res["label"].replace("_", " ")
    st.success(f"Detected: {label} ({res['score']*100:.1f}%)")
    status = "healthy" if "healthy" in label.lower() else "disease"
    msg = f"{KB_TE[status][0]} {KB_TE[status][1]}" if code == "te" else ("Plant is healthy, no medicine needed." if status == "healthy" else "Leaf disease detected. Spray Mancozeb 2g per liter of water every 7 days.")
    st.info(msg)
    speak_audio(msg, code)

st.divider()
st.subheader("2. Ask AI Doctor by Voice or Text")
audio = st.audio_input("Click mic -> speak -> stop:")
q_txt = ""
if audio:
    r = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio.getvalue())) as src:
            q_txt = r.recognize_google(r.record(src), language=locale)
    except Exception:
        st.warning("Could not hear clearly, please speak again.")

q = st.text_input("Your Question:", value=q_txt)
if q.strip():
    if code == "te":
        ans = KB_TE[status][0] if any(w in q for w in ["రోగం", "ఏమిటి", "వ్యాధి", "ఎలా ఉంది"]) else KB_TE[status][1]
    else:
        ans = "Plant is healthy, no medicine needed." if status == "healthy" else "Spray Mancozeb 2g per liter of water every 7 days for 2 to 3 times."
    st.success(ans)
    speak_audio(ans, code)
