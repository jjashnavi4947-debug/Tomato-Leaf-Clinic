import streamlit as st
from PIL import Image
from transformers import pipeline
from gtts import gTTS
import speech_recognition as sr
import io, requests, urllib.parse

st.set_page_config(page_title="Tomato Leaf Clinic", page_icon="🍅")
st.title("🍅 Tomato Leaf Clinic — Voice & Multilingual AI")

LANGS = {
    "English": ("English", "en", "en-IN"),
    "Telugu": ("Telugu", "te", "te-IN"),
    "Hindi": ("Hindi", "hi", "hi-IN"),
    "Tamil": ("Tamil", "ta", "ta-IN"),
    "Kannada": ("Kannada", "kn", "kn-IN"),
}

@st.cache_resource
def load_model():
    return pipeline("image-classification", model="wellCh4n/tomato-leaf-disease-classification-resnet50")

def tr(txt, src, dst):
    if src == dst or not txt.strip():
        return txt
    try:
        r = requests.get("https://googleapis.com", params={"client": "gtx", "sl": src, "tl": dst, "dt": "t", "q": txt}, timeout=5)
        return "".join(p[0] for p in r.json()[0] if p[0])
    except Exception:
        return txt

def ask_free_ai(q_en, context):
    prompt = (
        f"You are a direct tomato farming advisor. {context}"
        f"Answer ONLY the exact question asked in ONE very short sentence (maximum 8 words). "
        f"Do NOT add extra dosage, timing, or instructions unless specifically asked. "
        f"Example: if asked 'which medicine to use?', reply ONLY 'You should use Mancozeb medicine.' "
        f"Question: {q_en}"
    )
    try:
        url = f"https://pollinations.ai{urllib.parse.quote(prompt)}"
        r = requests.get(url, timeout=10)
        if r.status_code == 200 and r.text.strip():
            return r.text.strip().split(".")[0] + "."
    except Exception:
        pass
    return "You should use Mancozeb medicine."

def speak_audio(txt, code):
    fp = io.BytesIO()
    gTTS(text=txt, lang=code).write_to_fp(fp)
    st.audio(fp.getvalue(), format="audio/mp3")

img_file = st.file_uploader("1. Upload tomato leaf photo:", type=["jpg", "jpeg", "png"])
choice = st.radio("Select Language:", list(LANGS.keys()), horizontal=True)
lang_name, code, locale = LANGS[choice]

leaf_info = ""
if img_file:
    img = Image.open(img_file).convert("RGB")
    st.image(img, width=280)
    res = load_model()(img)[0]
    label = res["label"].replace("_", " ")
    st.success(f"Detected: {label} ({res['score']*100:.1f}%)")
    leaf_info = f"Detected leaf condition: {label}. "
    en_diag = "This tomato plant is healthy." if "healthy" in label.lower() else f"This leaf has {label}."
    msg = tr(en_diag, "en", code)
    st.info(msg)
    speak_audio(msg, code)

st.divider()
st.subheader("2. Ask AI Doctor by Voice or Text")
audio = st.audio_input("Click mic -> wait 1 sec -> speak full sentence -> stop:")
q_txt = ""
if audio:
    r = sr.Recognizer()
    r.pause_threshold = 2.0
    try:
        with sr.AudioFile(io.BytesIO(audio.getvalue())) as src:
            q_txt = r.recognize_google(r.record(src), language=locale)
    except Exception:
        st.warning("Could not hear clearly, please speak again.")

c1, c2 = st.columns([5, 1.2])
with c1:
    q = st.text_input("Your Question:", value=q_txt)
with c2:
    st.write("")
    st.write("")
    ask_clicked = st.button("🔍 Ask", use_container_width=True)

if (ask_clicked or q.strip()) and q.strip():
    q_en = tr(q, code, "en")
    ans_en = ask_free_ai(q_en, leaf_info)
    ans_local = tr(ans_en, "en", code)
    st.success(ans_local)
    speak_audio(ans_local, code)
