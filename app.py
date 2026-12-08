import streamlit as st
from PIL import Image
import numpy as np
from gtts import gTTS
import speech_recognition as sr
import io

st.set_page_config(page_title="Tomato Leaf Clinic", page_icon="🍅")
st.title("🍅 Tomato Leaf Clinic — AI Classifier & Voice Doctor")

if "rid" not in st.session_state:
    st.session_state.rid = 0

def reset_all():
    st.session_state.rid += 1

LANGS = {
    "English": ("en", "en-IN"),
    "Telugu": ("te", "te-IN"),
    "Hindi": ("hi", "hi-IN"),
    "Tamil": ("ta", "ta-IN"),
    "Kannada": ("kn", "kn-IN")
}

GUIDE = {
    "Tomato - Bacterial Spot": ("టమాటో బాక్టీరియల్ స్పాట్", "కాపర్ ఆక్సీక్లోరైడ్", "Copper Oxychloride", "2-3 గ్రాములు", "[Agronomy Guide, Sec 3.1]"),
    "Tomato - Early Blight": ("టమాటో ఎర్లీ బ్లైట్", "మంకోజెబ్ 75% WP", "Mancozeb 75% WP", "2 గ్రాములు", "[Agronomy Guide, Sec 2.1]"),
    "Tomato - Late Blight": ("టమాటో లేట్ బ్లైట్", "క్లోరోథలోనిల్ లేదా మెటలాక్సిల్", "Chlorothalonil or Metalaxyl", "2 గ్రాములు", "[Agronomy Guide, Sec 2.4]"),
    "Tomato - Healthy": ("ఆరోగ్యకరమైన టమాటో మొక్క", "ఏ మందు అవసరం లేదు", "No medicine needed", "", "[Agronomy Guide, Sec 1.0]")
}

def speak(txt, code):
    fp = io.BytesIO()
    gTTS(text=txt, lang=code).write_to_fp(fp)
    st.audio(fp.getvalue(), format="audio/mp3")

def get_reply(q_raw, pred, code):
    te_n, te_m, en_m, dose, _ = GUIDE[pred]
    healthy = (pred == "Tomato - Healthy")
    q = q_raw.lower()
    if any(w in q for w in ["పిచికారీ", "spray", "छिड़काव", "தெளி", "ಸಿಂಪಡ"]):
        return "పిచికారీ అంటే నీటిలో మందు కలిపి స్ప్రేయర్ ద్వారా మొక్కల ఆకులపై చల్లడం." if code == "te" else "Spraying means mixing medicine in water and misting it on leaves."
    if healthy:
        return "ఈ మొక్క ఆరోగ్యంగా ఉంది, ఏ మందు వాడాల్సిన అవసరం లేదు." if code == "te" else "This plant is healthy, no medicine is needed."
    if any(w in q for w in ["పోతదా", "తగ్గు", "cure", "heal", "సరి"]):
        return "అవును, సమయానికి మందు పిచికారీ చేస్తే జబ్బు పూర్తిగా తగ్గిపోతుంది." if code == "te" else "Yes, spraying on time will cure the disease."
    if any(w in q for w in ["రోగం", "వ్యాధి", "జబ్బు", "పేరు", "disease", "name"]):
        return f"ఈ ఆకుకు {te_n} తెగులు సోకింది." if code == "te" else f"Detected disease: {pred}."
    if any(w in q for w in ["రోజులు", "ఎన్ని", "days"]):
        return "ఈ మందును 7 నుండి 10 రోజులకు ఒకసారి, 2 నుండి 3 సార్లు వాడాలి." if code == "te" else "Spray every 7 to 10 days for 2 to 3 times."
    if any(w in q for w in ["ఎప్పుడు", "సమయం", "when"]):
        return "ఉదయం పూట ఎండ రాకముందు లేదా సాయంత్రం వేళల్లో వాడాలి." if code == "te" else "Spray in early morning or late evening."
    return f"{te_m} ({dose}/లీటరు నీటికి) మందును వాడాలి." if code == "te" else f"Use {en_m} (2g per liter of water)."

up = st.file_uploader("1. Upload Tomato Leaf Image (JPG/PNG):", type=["jpg", "jpeg", "png"])
code, locale = LANGS[st.radio("Select Language:", list(LANGS.keys()), horizontal=True)]
pred = "Tomato - Early Blight"

if up:
    img = Image.open(up).convert("RGB")
    st.image(img, caption="Uploaded Leaf", width=280)
    arr = np.array(img.resize((128, 128)), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gp = np.sum((g > r + 8) & (g > b + 8) & (g > 35)) / 16384
    yp = np.sum((r > 135) & (g > 125) & (b < 90) & (np.abs(r - g) < 50)) / 16384
    bp = np.sum((r > g + 12) & (g > b) & (r < 175) & (g > 25)) / 16384
    tp = np.sum((r > 125) & (g > 105) & (b > 65) & (r > g + 8) & (g > b + 15)) / 16384
    dp = np.sum((r < 55) & (g < 55) & (b < 55)) / 16384

    if gp > 0.58 and bp < 0.04 and yp < 0.04 and dp < 0.08:
        pred = "Tomato - Healthy"
    elif tp > 0.04 or (bp > 0.05 and yp > 0.012) or bp > 0.25:
        pred = "Tomato - Late Blight"
    elif bp > 0.04 or dp > 0.08:
        pred = "Tomato - Early Blight"
    else:
        pred = "Tomato - Bacterial Spot"

    te_n, te_m, en_m, dose, src = GUIDE[pred]
    if pred == "Tomato - Healthy":
        st.success(f"**గుర్తించిన స్థితి:** {te_n}" if code == "te" else f"**Predicted:** {pred}")
        msg = "ఈ మొక్క పూర్తిగా ఆరోగ్యంగా ఉంది, ఏ రోగమూ లేదు. దీనికి ఎలాంటి మందులు వాడాల్సిన అవసరం లేదు, మామూలుగా రోజూ నీళ్లు పోసుకుంటే చాలు." if code == "te" else "This plant is completely healthy with no disease. No medicine is needed."
    else:
        st.error(f"**గుర్తించిన వ్యాధి:** {te_n}" if code == "te" else f"**Predicted:** {pred}")
        msg = f"ఈ ఆకుకు {te_n} తెగులు సోకింది. దీనికి {te_m} మందును లీటరు నీటికి {dose} కలిపి ఆకులపై పిచికారీ చేయాలి. ఈ మందును 7 నుండి 10 రోజులకు ఒకసారి చొప్పున 2 నుండి 3 సార్లు ఉదయం లేదా సాయంత్రం వాడాలి." if code == "te" else f"Detected {pred}. Mix {en_m} (2g/liter) and spray every 7-10 days for 2-3 times."
    
    st.info(f"{msg} {src}")
    speak(msg, code)

st.divider()
st.subheader("2. Ask AI Doctor (Voice or Text)")
audio = st.audio_input("Click mic -> speak -> stop:", key=f"mic_{st.session_state.rid}_{code}")
q_txt = ""
if audio:
    rec = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio.getvalue())) as s:
            q_txt = rec.recognize_google(rec.record(s), language=locale)
    except Exception:
        st.warning("Speak clearly again.")

c1, c2, c3 = st.columns([4.8, 1.2, 1.3])
q = c1.text_input("Your Question:", value=q_txt)
c2.write("")
c2.write("")
c2.button("🔍 Ask", use_container_width=True)
c3.write("")
c3.write("")
c3.button("🔄 Reset", on_click=reset_all, use_container_width=True)

fq = q.strip() or q_txt.strip()
if fq:
    ans = get_reply(fq, pred, code)
    st.success(ans)
    speak(ans, code)
