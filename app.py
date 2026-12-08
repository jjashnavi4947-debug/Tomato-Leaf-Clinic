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

ADVICE_DB = {
    "healthy": {
        "te": ("ఈ మొక్క పూర్తిగా ఆరోగ్యంగా ఉంది, ఏ రోగమూ లేదు.", "దీనికి ఎలాంటి మందు అవసరం లేదు, మామూలుగా నీళ్లు పోసుకుంటే చాలు.", "మందు అవసరం లేదు, రోజూ నీళ్లు పోయండి."),
        "en": ("This plant is completely healthy with no disease.", "No medicine or spray is needed, just regular watering.", "No medicine needed, continue regular watering."),
        "hi": ("यह पौधा पूरी तरह स्वस्थ है, कोई बीमारी नहीं है।", "किसी दवा की जरूरत नहीं है, बस नियमित पानी दें।", "दवा की जरूरत नहीं है, रोज पानी दें।"),
        "ta": ("இந்தச் செடி மிகவும் ஆரோக்கியமாக உள்ளது, எந்த நோயும் இல்லை.", "மருந்து தேவையில்லை, வழக்கம்போல் தண்ணீர் ஊற்றவும்.", "மருந்து தேவையில்லை, தினமும் தண்ணீர் ஊற்றவும்."),
        "kn": ("ಈ ಗಿಡ ಸಂಪೂರ್ಣವಾಗಿ ಆರೋಗ್ಯವಾಗಿದೆ, ಯಾವುದೇ ರೋಗವಿಲ್ಲ.", "ಯಾವುದೇ ಔಷಧಿ ಅಗತ್ಯವಿಲ್ಲ, ಮಾಮೂಲಿಯಂತೆ ನೀರು ಹಾಕಿ.", "ಔಷಧಿ ಅಗತ್ಯವಿಲ್ಲ, ಪ್ರತಿದಿನ ನೀರು ಹಾಕಿ.")
    },
    "disease": {
        "te": ("ఈ ఆకుకు తెగులు సోకింది.", "మంకోజెబ్ (Mancozeb) మందును లీటరు నీటికి 2 గ్రాములు కలిపి ఆకులపై పిచికారీ చేయాలి.", "ఈ మందును 7 రోజులకు ఒకసారి చొప్పున 2 నుండి 3 సార్లు ఉదయం లేదా సాయంత్రం వాడాలి."),
        "en": ("Leaf disease detected on this tomato plant.", "Mix 2g of Mancozeb in 1 liter of water and spray on leaves.", "Spray once every 7 days for 2 to 3 times in morning or evening."),
        "hi": ("इस टमाटर के पत्ते में रोग लगा है।", "प्रति लीटर पानी में 2 ग्राम मैनकोज़ेब मिलाकर पत्तों पर छिड़काव करें।", "हर 7 दिन में एक बार, 2 से 3 बार सुबह या शाम छिड़काव करें।"),
        "ta": ("இந்த தக்காளி இலையில் நோய் தாக்கியுள்ளது.", "ஒரு லிட்டர் தண்ணீரில் 2 கிராம் மேன்கோசெப் கலந்து இலைகளில் தெளிக்கவும்.", "7 நாட்களுக்கு ஒருமுறை 2 முதல் 3 முறை காலை அல்லது மாலையில் தெளிக்கவும்."),
        "kn": ("ಈ ಟೊಮೆಟೊ ಎಲೆಗೆ ರೋಗ ತಗುಲಿದೆ.", "ಪ್ರತಿ ಲೀಟರ್ ನೀರಿಗೆ 2 ಗ್ರಾಂ ಮ್ಯಾಂಕೋಜೆಬ್ ಬೆರೆಸಿ ಎಲೆಗಳ ಮೇಲೆ ಸಿಂಪಡಿಸಿ.", "7 ದಿನಗಳಿಗೊಮ್ಮೆ 2 ರಿಂದ 3 ಬಾರಿ ಬೆಳಿಗ್ಗೆ ಅಥವಾ ಸಂಜೆ ಸಿಂಪಡಿಸಿ.")
    }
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
    d_name, d_med, _ = ADVICE_DB[status][code]
    msg = f"{d_name} {d_med}"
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
    d_name, d_med, d_days = ADVICE_DB[status][code]
    ql = q.lower()
    if any(w in ql for w in ["రోగం", "ఏమిటి", "వ్యాధి", "disease", "what", "रोग", "நோய்", "ರೋಗ"]):
        ans = d_name
    elif any(w in ql for w in ["రోజులు", "ఎప్పుడు", "ఎన్ని", "days", "when", "how many", "दिन", "कब", "நாட்கள்", "ದಿನ"]):
        ans = d_days
    else:
        ans = f"{d_med} {d_days}"
    st.success(ans)
    speak_audio(ans, code)
