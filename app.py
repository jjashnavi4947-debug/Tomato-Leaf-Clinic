import streamlit as st
from PIL import Image
from transformers import pipeline
from groq import Groq
from gtts import gTTS
import io, re, os

st.set_page_config(page_title="Tomato Leaf Clinic (Multilingual AI)", page_icon="🍅", layout="centered")
st.title("🍅 Tomato Leaf Clinic — Multilingual AI Doctor")
st.write("Upload a tomato leaf photo, choose your language, and listen or ask questions by voice/text.")

if "reset_id" not in st.session_state:
    st.session_state.reset_id = 0

def do_reset():
    st.session_state.reset_id += 1

LANG_MAP = {
    "English": ("English", "en"),
    "తెలుగు (Telugu)": ("Telugu", "te"),
    "हिन्दी (Hindi)": ("Hindi", "hi"),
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
def voice_to_text(key, audio_bytes, fname, lang_code):
    client, _ = get_groq_client(key)
    res = client.audio.transcriptions.create(
        file=(fname, audio_bytes),
        model="whisper-large-v3-turbo",
        language=lang_code,
        temperature=0.0
    )
    return res.text.strip()

@st.cache_data(show_spinner=False)
def get_farmer_advice(key, prompt_text, target_lang_name):
    client, models = get_groq_client(key)
    sys = (
        f"You are a friendly village farming advisor helping a tomato farmer. Reply ONLY in simple, everyday spoken {target_lang_name} "
        "(strictly NO formal, bookish, or heavy Sanskritized words; use plain conversational words that a village farmer uses daily). "
        "Keep it short (3 crisp sentences): 1) what happened to the leaf, 2) simple medicine/spray to use now, 3) one easy care tip. No markdown symbols."
    )
    for m in models:
        try:
            r = client.chat.completions.create(model=m, temperature=0.2, max_tokens=400, messages=[{"role": "system", "content": sys}, {"role": "user", "content": prompt_text}])
            if r.choices[0].message.content.strip():
                return r.choices[0].message.content.strip()
        except Exception:
            continue
    return ""

groq_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))
if not groq_key.strip():
    with st.sidebar:
        st.header("🔑 API Settings")
        groq_key = st.text_input("Enter Groq API Key (gsk_...):", type="password")

st.subheader("1️⃣ Leaf Photo Diagnosis")
uploaded_img = st.file_uploader("Upload a clear photo of the tomato leaf:", type=["jpg", "jpeg", "png"])

selected_lang = st.radio("🌐 Select Language:", list(LANG_MAP.keys()), horizontal=True)
lang_name, lang_code = LANG_MAP[selected_lang]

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
        diag_advice = get_farmer_advice(groq_key, f"Tomato leaf diagnosed with: {detected_disease}. Explain in very simple spoken {lang_name} what this problem is and how the farmer should treat it.", lang_name)
        if diag_advice:
            st.info(diag_advice)
            st.audio(make_voice_audio(diag_advice, lang_code), format="audio/mp3")

st.divider()
st.subheader("2️⃣ Ask AI Doctor by Voice or Text")
q_mode = st.radio("Choose Question Mode:", ["🎙️ Speak (Voice-to-Text)", "⌨️ Type Question"], horizontal=True)

c1, c2 = st.columns([5, 1.2])
with c2:
    st.write(""); st.write("")
    st.button("🔄 Reset", on_click=do_reset, use_container_width=True)

farmer_q = ""
with c1:
    if q_mode == "🎙️ Speak (Voice-to-Text)":
        audio = st.audio_input(f"Click mic → speak in {lang_name} → click stop:", key=f"fmic_{st.session_state.reset_id}_{lang_code}")
        if audio and groq_key.strip():
            spoken = voice_to_text(groq_key, audio.getvalue(), audio.name, lang_code)
            st.write(f"🗣️ **Recognized ({lang_name}):** {spoken}")
            farmer_q = spoken
    else:
        farmer_q = st.text_input(f"Type your question in {lang_name}:", key=f"ftxt_{st.session_state.reset_id}")

if farmer_q.strip() and groq_key.strip():
    context_note = f" (Leaf photo detected: {detected_disease})" if detected_disease else ""
    reply = get_farmer_advice(groq_key, f"Farmer asks{context_note}: {farmer_q}.", lang_name)
    if reply:
        st.success(reply)
        st.audio(make_voice_audio(reply, lang_code), format="audio/mp3")
