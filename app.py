import streamlit as st
from PIL import Image
from transformers import pipeline
from gtts import gTTS
from groq import Groq
import speech_recognition as sr
import io, os

st.set_page_config(page_title="Tomato Leaf Clinic", page_icon="🍅")
st.title("🍅 Tomato Leaf Clinic — Voice & Multilingual AI")

LANGS = {
    "English": ("English", "en", "en-IN"),
    "Telugu": ("Telugu", "te", "te-IN"),
    "Hindi": ("Hindi", "hi", "hi-IN"),
    "Tamil": ("Tamil", "ta", "ta-IN"),
    "Kannada": ("Kannada", "kn", "kn-IN"),
}

saved_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))
with st.sidebar:
    st.header("🔑 API Settings")
    user_key = st.text_input("Enter Groq API Key (gsk_...):", value=saved_key, type="password")

@st.cache_resource
def load_model():
    return pipeline("image-classification", model="wellCh4n/tomato-leaf-disease-classification-resnet50")

def ask_ai_direct(key, prompt_text, lang_name):
    if not key.strip():
        return "Please enter Groq API Key in the left sidebar."
    client = Groq(api_key=key.strip())
    skip = ["whisper", "guard", "vision", "tts", "playai", "qwen", "deepseek", "r1", "oss", "allam"]
    all_m = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in skip)]
    big = [m for m in all_m if "llama-4" in m.lower() or "70b" in m.lower() or "versatile" in m.lower()]
    models = big + [m for m in all_m if m not in big]
    sys = f"You are a helpful agricultural doctor. Reply ONLY in simple, everyday spoken {lang_name} in 1 or 2 short sentences. No English words, no markdown."
    for m in models:
        try:
            res = client.chat.completions.create(
                model=m,
                temperature=0.1,
                max_tokens=200,
                messages=[{"role": "system", "content": sys}, {"role": "user", "content": prompt_text}]
            )
            txt = res.choices[0].message.content.strip()
            if txt:
                return txt
        except Exception as e:
            last_err = str(e)
            continue
    return f"API Error: {last_err}"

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
    diag_prompt = f"Tomato leaf is healthy." if "healthy" in label.lower() else f"Tomato leaf has {label}. State disease name and medicine dosage per liter of water in {lang_name}."
    msg = ask_ai_direct(user_key, diag_prompt, lang_name)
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
    ans = ask_ai_direct(user_key, f"{leaf_info}Farmer asks in {lang_name}: {q}", lang_name)
    st.success(ans)
    speak_audio(ans, code)
