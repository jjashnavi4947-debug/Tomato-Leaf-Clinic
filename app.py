import streamlit as st
from PIL import Image
from transformers import pipeline
from groq import Groq
from gtts import gTTS
import io, re, os

st.set_page_config(page_title="Tomato Leaf Clinic (Multilingual AI)", page_icon="🍅", layout="centered")
st.title("🍅 Tomato Leaf Clinic — Multilingual AI Doctor")
st.write("Upload a tomato leaf photo, select your language, and listen or ask questions by voice/text.")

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

DISEASE_TE = {
    "healthy": "ఈ మొక్క పూర్తిగా ఆరోగ్యంగా ఉంది, ఏ రోగమూ లేదు.",
    "bacterial spot": "ఈ ఆకుకు బాక్టీరియా మచ్చ తెగులు (Bacterial Spot) ఉంది.",
    "early blight": "ఈ ఆకుకు ముందస్తు ఆకు మాడు తెగులు (Early Blight) ఉంది.",
    "late blight": "ఈ ఆకుకు ఆలస్యపు ఆకు మాడు తెగులు (Late Blight) ఉంది.",
    "leaf mold": "ఈ ఆకుకు ఆకు బూజు తెగులు (Leaf Mold) ఉంది.",
    "septoria leaf spot": "ఈ ఆకుకు సెప్టోరియా ఆకు మచ్చ తెగులు (Septoria Leaf Spot) ఉంది.",
    "spider mites": "ఈ ఆకుకు ఎర్ర నల్లి పురుగు (Spider Mites) సోకింది.",
    "target spot": "ఈ ఆకుకు టార్గెట్ మచ్చ తెగులు (Target Spot) ఉంది.",
    "yellow leaf curl": "ఈ ఆకుకు ఆకు ముడత వైరస్ తెగులు (Yellow Leaf Curl Virus) ఉంది.",
    "mosaic virus": "ఈ ఆకుకు మొజాయిక్ వైరస్ తెగులు (Mosaic Virus) ఉంది.",
}

def get_telugu_disease(disease_en):
    low = disease_en.lower()
    for k, v in DISEASE_TE.items():
        if k in low:
            return v
    return f"ఈ ఆకుకు {disease_en} తెగులు ఉంది."

@st.cache_resource(show_spinner="Loading Tomato Leaf Disease Model...")
def load_leaf_model():
    return pipeline("image-classification", model="wellCh4n/tomato-leaf-disease-classification-resnet50")

@st.cache_resource(show_spinner=False)
def get_fast_client(key):
    client = Groq(api_key=key.strip())
    ids = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in ["whisper", "guard", "vision", "tts", "playai", "qwen", "deepseek", "r1", "oss"])]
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
def whisper_fast(key, audio_bytes, fname, lang_code):
    client, _ = get_fast_client(key)
    res = client.audio.transcriptions.create(
        file=(fname, audio_bytes),
        model="whisper-large-v3-turbo",
        language=lang_code,
        temperature=0.0
    )
    return res.text.strip()

@st.cache_data(show_spinner=False)
def quick_answer(key, question, disease, lang_name, lang_code):
    if "healthy" in disease.lower():
        return DISEASE_TE["healthy"] if lang_code == "te" else "This plant is healthy; no medicine is needed."
    if lang_code == "te" and any(w in question for w in ["రోగం", "ఏమిటి", "వ్యాధి", "జబ్బు", "disease"]):
        if not any(w in question for w in ["మందు", "రోజులు", "ఎలా", "ఎప్పుడు"]):
            return get_telugu_disease(disease)

    client, models = get_fast_client(key)
    ctx = f"Detected leaf condition: {disease}. " if disease else ""
    sys = (
        f"You are a fast agricultural doctor. {ctx}"
        f"Reply in ONE short, simple spoken {lang_name} sentence (max 15 words) answering ONLY what was asked. "
        "Example natural Telugu: 'దీనికి మంకోజెబ్ మందును లీటరు నీటికి 2 గ్రాములు కలిపి 7 రోజులకు ఒకసారి 2 సార్లు పిచికారీ చేయాలి.' "
        "No bookish words, no markdown."
    )
    for m in models:
        try:
            r = client.chat.completions.create(model=m, temperature=0.1, max_tokens=120, messages=[{"role": "system", "content": sys}, {"role": "user", "content": question}])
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
        diag_advice = get_telugu_disease(detected_disease) if lang_code == "te" else quick_answer(groq_key, f"What is {detected_disease} and its spray?", detected_disease, lang_name, lang_code)
        if diag_advice:
            st.info(diag_advice)
            st.audio(make_voice_audio(diag_advice, lang_code), format="audio/mp3")

st.divider()
st.subheader("2️⃣ Ask AI Doctor by Voice or Text")
q_mode = st.radio("Choose Question Mode:", ["🎙️ Speak (Voice-to-Text)", "⌨️ Type Question"], horizontal=True)

spoken_val = ""
if q_mode == "🎙️ Speak (Voice-to-Text)":
    audio = st.audio_input(f"Click mic → wait for 00:01 → speak in {lang_name} → click stop:", key=f"fmic_{st.session_state.reset_id}_{lang_code}")
    if audio and groq_key.strip():
        spoken_val = whisper_fast(groq_key, audio.getvalue(), audio.name, lang_code)

c1, c2 = st.columns([5, 1.2])
with c1:
    farmer_q = st.text_input(f"Your Question ({lang_name}):", value=spoken_val, key=f"ftxt_{st.session_state.reset_id}_{hash(spoken_val)}")
with c2:
    st.write(""); st.write("")
    st.button("🔄 Reset", on_click=do_reset, use_container_width=True)

if farmer_q.strip() and groq_key.strip():
    reply = quick_answer(groq_key, farmer_q, detected_disease, lang_name, lang_code)
    if reply:
        st.success(reply)
        st.audio(make_voice_audio(reply, lang_code), format="audio/mp3")
