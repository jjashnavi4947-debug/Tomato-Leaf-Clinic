import streamlit as st
from PIL import Image
from transformers import pipeline
from groq import Groq
from gtts import gTTS
import io, re

st.set_page_config(page_title="Tomato Leaf Clinic (Multilingual AI)", page_icon="🍅", layout="centered")
st.title("🍅 Tomato Leaf Clinic — Multilingual AI Doctor")
st.write("Upload a tomato leaf photo or speak/type your farming question in Telugu, Hindi, English, Tamil, or Kannada.")

if "reset_id" not in st.session_state:
    st.session_state.reset_id = 0

def do_reset():
    st.session_state.reset_id += 1

LANG_MAP = {
    "తెలుగు (Telugu)": ("Telugu", "te"),
    "हिन्दी (Hindi)": ("Hindi", "hi"),
    "English": ("English", "en"),
    "தமிழ் (Tamil)": ("Tamil", "ta"),
    "ಕನ್ನಡ (Kannada)": ("Kannada", "kn"),
}

@st.cache_resource(show_spinner="Loading Tomato Leaf Disease Model...")
def load_leaf_model():
    return pipeline("image-classification", model="wellCh4n/tomato-leaf-disease-classification-resnet50")

@st.cache_resource(show_spinner=False)
def get_groq_client(key):
    client = Groq(api_key=key.strip())
    ids = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in ["whisper", "guard", "vision", "tts", "playai", "qwen", "deepseek", "r1"])]
    fast = [m for m in ids if "8b" in m.lower() or "instant" in m.lower()]
    return client, fast + [m for m in ids if m not in fast]

@st.cache_data(show_spinner=False)
def make_voice_audio(text, lang_code):
    clean = re.sub(r'[*#`_]', '', text).strip()
    fp = io.BytesIO()
    gTTS(text=clean, lang=lang_code, slow=False).write_to_fp(fp)
    fp.seek(0)
    return fp.read()

@st.cache_data(show_spinner=False)
def voice_to_text(key, audio_bytes, fname):
    client, _ = get_groq_client(key)
    res = client.audio.transcriptions.create(
        file=(fname, audio_bytes),
        model="whisper-large-v3-turbo",
        prompt="Tomato leaf disease, blight, yellow spots, curling leaves, pesticide, fertilizer, టమాటో ఆకు మచ్చలు, ఎరువు, మందు, टमाटर के पत्ते की बीमारी.",
        temperature=0.0
    )
    return res.text.strip()

@st.cache_data(show_spinner=False)
def get_farmer_advice(key, prompt_text, target_lang_name):
    client, models = get_groq_client(key)
    sys = (
        f"You are a helpful agricultural doctor for tomato farmers. Reply ONLY in {target_lang_name} using simple, everyday words that an uneducated farmer can easily understand when read aloud. "
        "Keep it crisp (3-4 short sentences): state the disease/problem clearly, immediate organic/chemical remedy, and 1 prevention tip. No markdown symbols."
    )
    for m in models:
        try:
            r = client.chat.completions.create(model=m, temperature=0.2, max_tokens=400, messages=[{"role": "system", "content": sys}, {"role": "user", "content": prompt_text}])
            if r.choices[0].message.content.strip():
                return r.choices[0].message.content.strip()
        except Exception:
            continue
    return ""

with st.sidebar:
    st.header("🔑 Settings")
    groq_key = st.text_input("Enter Groq API Key (gsk_...):", type="password")
    selected_lang = st.selectbox("🌐 Select Farmer Language:", list(LANG_MAP.keys()))

lang_name, lang_code = LANG_MAP[selected_lang]

st.subheader("1️⃣ Leaf Photo Diagnosis (ఆకు ఫోటో పరీక్ష)")
uploaded_img = st.file_uploader("Upload a clear photo of the tomato leaf:", type=["jpg", "jpeg", "png"])

detected_disease = ""
if uploaded_img:
    img = Image.open(uploaded_img).convert("RGB")
    st.image(img, caption="Uploaded Tomato Leaf", width=320)
    clf = load_leaf_model()
    preds = clf(img)
    top_pred = preds[0]
    detected_disease = top_pred["label"].replace("_", " ")
    conf = top_pred["score"] * 100
    st.success(f"**Detected Condition:** {detected_disease} (`{conf:.1f}%` confidence)")

    if groq_key.strip():
        diag_advice = get_farmer_advice(groq_key, f"Tomato leaf diagnosed with: {detected_disease}. Explain what this is and how the farmer should treat it.", lang_name)
        if diag_advice:
            st.info(diag_advice)
            st.audio(make_voice_audio(diag_advice, lang_code), format="audio/mp3")
    else:
        st.warning("Enter Groq API Key in sidebar to get voice & local-language treatment advice.")

st.divider()
st.subheader("2️⃣ Ask AI Doctor by Voice or Text (మాట్లాడి లేదా టైప్ చేసి అడగండి)")
q_mode = st.radio("Choose Mode:", ["🎙️ Speak (Voice-to-Text)", "⌨️ Type Question"], horizontal=True)

c1, c2 = st.columns([5, 1.2])
with c2:
    st.write(""); st.write("")
    st.button("🔄 Reset", on_click=do_reset, use_container_width=True)

farmer_q = ""
with c1:
    if q_mode == "🎙️ Speak (Voice-to-Text)":
        audio = st.audio_input("Click mic → speak in Telugu / Hindi / English / Tamil / Kannada:", key=f"fmic_{st.session_state.reset_id}")
        if audio:
            if not groq_key.strip():
                st.error("Enter Groq API Key in sidebar first!")
            else:
                spoken = voice_to_text(groq_key, audio.getvalue(), audio.name)
                st.write(f"🗣️ **You said:** {spoken}")
                farmer_q = spoken
    else:
        farmer_q = st.text_input("Type your question in any language:", key=f"ftxt_{st.session_state.reset_id}")

if farmer_q.strip():
    if not groq_key.strip():
        st.error("Enter Groq API Key in sidebar!")
    else:
        context_note = f" (Leaf photo detected: {detected_disease})" if detected_disease else ""
        reply = get_farmer_advice(groq_key, f"Farmer asks{context_note}: {farmer_q}. Reply in the exact same language the farmer spoke/typed (or {lang_name}).", lang_name)
        if reply:
            st.success(reply)
            st.audio(make_voice_audio(reply, lang_code), format="audio/mp3")
