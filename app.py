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
    big = [m for m in ids if "70b" in m.lower() or "120b" in m.lower() or "versatile" in m.lower()]
    return client, big + [m for m in ids if m not in big]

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
        f"You are an experienced agricultural doctor talking to a tomato farmer. Write ONLY in natural, grammatically correct, everyday spoken {target_lang_name}. "
        "Keep it simple and clear in 3 short sentences: 1) what the leaf disease is, 2) exact medicine/spray to use, 3) simple care tip. "
        "Example of natural Telugu style: 'మీ టమాటో ఆకులకు సెప్టోరియా ఆకు మచ్చ తెగులు వచ్చింది. దీనికి మంకోజెబ్ (Mancozeb) మందును లీటరు నీటికి 2 గ్రాముల చొప్పున కలిపి ఆకులపై పిచికారీ చేయండి. మచ్చలు ఉన్న కింది ఆకులను తీసివేసి మొక్కల మొదళ్లలో నీరు నిలవకుండా చూడండి.' "
        "Follow that exact natural, clean tone in the requested language. Output plain text only, no numbers or markdown."
    )
    for m in models:
        try:
            r = client.chat.completions.create(model=m, temperature=0.1, max_tokens=450, messages=[{"role": "system", "content": sys}, {"role": "user", "content": prompt_text}])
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
        diag_advice = get_farmer_advice(groq_key, f"Tomato leaf diagnosed with: {detected_disease}. Give simple spoken advice in {lang_name}.", lang_name)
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
    reply = get_farmer_advice(groq_key, f"Farmer asks{context_note}: {farmer_q}. Answer clearly in {lang_name}.", lang_name)
    if reply:
        st.success(reply)
        st.audio(make_voice_audio(reply, lang_code), format="audio/mp3")
