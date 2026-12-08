import streamlit as st
from PIL import Image
from transformers import pipeline
from gtts import gTTS
from groq import Groq
import speech_recognition as sr
import io, os, requests

st.set_page_config(page_title="Tomato Leaf Clinic", page_icon="🍅")
st.title("🍅 Tomato Leaf Clinic — Voice & Multilingual AI")

LANGS = {
    "English": ("en", "en-IN"),
    "Telugu": ("te", "te-IN"),
    "Hindi": ("hi", "hi-IN"),
    "Tamil": ("ta", "ta-IN"),
    "Kannada": ("kn", "kn-IN"),
}

saved_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))
with st.sidebar:
    st.header("🔑 API Settings")
    user_key = st.text_input("Enter Groq API Key (gsk_...):", value=saved_key, type="password")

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

def ask_ai(key, q_en, context):
    if not key.strip():
        return "Please enter Groq API Key in the left sidebar."
    client = Groq(api_key=key.strip())
    skip = ["whisper", "guard", "vision", "tts", "playai", "qwen", "deepseek", "r1", "oss", "allam"]
    all_m = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in skip)]
    llama_m = [m for m in all_m if "llama" in m.lower()]
    models = llama_m + [m for m in all_m if m not in llama_m]
    for m in models:
        try:
            res = client.chat.completions.create(
                model=m,
                temperature=0.1,
                max_tokens=120,
                messages=[
                    {"role": "system", "content": f"You are a helpful farming advisor. {context} Reply strictly in English only, in 1 or 2 simple sentences answering the exact question directly."},
                    {"role": "user", "content": q_en}
                ]
            )
            if res.choices[0].message.content.strip():
                return res.choices[0].message.content.strip()
        except Exception:
            continue
    return "Could not get an answer right now."

def speak_audio(txt, code):
    fp = io.BytesIO()
    gTTS(text=txt, lang=code).write_to_fp(fp)
    st.audio(fp.getvalue(), format="audio/mp3")

img_file = st.file_uploader("1. Upload tomato leaf photo:", type=["jpg", "jpeg", "png"])
choice = st.radio("Select Language:", list(LANGS.keys()), horizontal=True)
code, locale = LANGS[choice]

leaf_info = ""
if img_file:
    img = Image.open(img_file).convert("RGB")
    st.image(img, width=280)
    res = load_model()(img)[0]
    label = res["label"].replace("_", " ")
    st.success(f"Detected: {label} ({res['score']*100:.1f}%)")
    leaf_info = f"Detected leaf condition: {label}. "
    en_diag = "Your tomato plant is healthy and needs no medicine." if "healthy" in label.lower() else f"Your leaf has {label}. Spray Mancozeb 2g per liter of water every 7 days."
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

q = st.text_input("Your Question:", value=q_txt)
if q.strip():
    q_en = tr(q, code, "en")
    ans_en = ask_ai(user_key, q_en, leaf_info)
    ans_local = tr(ans_en, "en", code)
    st.success(ans_local)
    speak_audio(ans_local, code)
