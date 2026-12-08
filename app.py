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

FULL_DIAG_DB = {
    "healthy": {
        "te": "ఈ మొక్క పూర్తిగా ఆరోగ్యంగా ఉంది, ఏ రోగమూ లేదు. దీనికి ఎలాంటి మందులు వాడాల్సిన అవసరం లేదు, మామూలుగా రోజూ నీళ్లు పోసుకుంటే చాలు.",
        "en": "This tomato plant is completely healthy with no disease. No medicine or spray is needed, just continue regular daily watering.",
        "hi": "यह टमाटर का पौधा पूरी तरह स्वस्थ है, कोई रोग नहीं है। किसी दवा की जरूरत नहीं है, बस नियमित पानी देते रहें।",
        "ta": "இந்த தக்காளி செடி மிகவும் ஆரோக்கியமாக உள்ளது, எந்த நோயும் இல்லை. மருந்து தேவையில்லை, தினமும் தண்ணீர் ஊற்றினால் போதும்.",
        "kn": "ಈ ಟೊಮೆಟೊ ಗಿಡ ಸಂಪೂರ್ಣವಾಗಿ ಆರೋಗ್ಯವಾಗಿದೆ, ಯಾವುದೇ ರೋಗವಿಲ್ಲ. ಔಷಧಿ ಅಗತ್ಯವಿಲ್ಲ, ಪ್ರತಿದಿನ ನೀರು ಹಾಕಿದರೆ ಸಾಕು."
    },
    "disease": {
        "te": "ఈ ఆకుకు తెగులు సోకింది. దీనికి మంకోజెబ్ (Mancozeb) మందును లీటరు నీటికి 2 గ్రాములు కలిపి ఆకులపై పిచికారీ చేయాలి. ఈ మందును 7 రోజులకు ఒకసారి చొప్పున 2 నుండి 3 సార్లు ఉదయం లేదా సాయంత్రం వాడాలి.",
        "en": "Leaf disease detected. Mix 2 grams of Mancozeb in 1 liter of water and spray on leaves. Use this medicine once every 7 days for 2 to 3 times in the morning or evening.",
        "hi": "पत्ती में रोग लगा है। प्रति लीटर पानी में 2 ग्राम मैनकोज़ेब मिलाकर पत्तों पर छिड़काव करें। इस दवा को हर 7 दिन में एक बार, 2 से 3 बार सुबह या शाम को डालें।",
        "ta": "இலையில் நோய் தாக்கியுள்ளது. ஒரு லிட்டர் தண்ணீரில் 2 கிராம் மேன்கோசெப் கலந்து இலைகளில் தெளிக்கவும். இந்த மருந்தை 7 நாட்களுக்கு ஒருமுறை 2 முதல் 3 முறை காலை அல்லது மாலையில் பயன்படுத்தவும்.",
        "kn": "ಎಲೆಗೆ ರೋಗ ತಗುಲಿದೆ. ಪ್ರತಿ ಲೀಟರ್ ನೀರಿಗೆ 2 ಗ್ರಾಂ ಮ್ಯಾಂಕೋಜೆಬ್ ಬೆರೆಸಿ ಎಲೆಗಳ ಮೇಲೆ ಸಿಂಪಡಿಸಿ. ಈ ಔಷಧಿಯನ್ನು 7 ದಿನಗಳಿಗೊಮ್ಮೆ 2 ರಿಂದ 3 ಬಾರಿ ಬೆಳಿಗ್ಗೆ ಅಥವಾ ಸಂಜೆ ಬಳಸಿ."
    }
}

QA_DB = {
    "te": {
        "spray": "పిచికారీ అంటే నీటిలో మందు కలిపి స్ప్రేయర్ ద్వారా మొక్కల ఆకులపై సన్నని తుంపరలుగా చల్లడం.",
        "cure": "అవును, తెగులు సోకిన ఆకులను తీసేసి 7 రోజులకు ఒకసారి మందు పిచికారీ చేస్తే జబ్బు పూర్తిగా తగ్గిపోతుంది.",
        "healthy_cure": "ఈ మొక్క ఇప్పటికే ఆరోగ్యంగా ఉంది, ఏ జబ్బూ లేదు.",
        "disease_name": "ఈ ఆకుకు ఆకు మచ్చ తెగులు సోకింది.",
        "healthy_name": "ఈ మొక్క పూర్తిగా ఆరోగ్యంగా ఉంది, ఏ రోగమూ లేదు.",
        "days": "ఈ మందును 7 రోజులకు ఒకసారి చొప్పున 2 నుండి 3 సార్లు వాడాలి.",
        "when": "ఉదయం పూట ఎండ రాకముందు లేదా సాయంత్రం వేళల్లో మందు పిచికారీ చేయాలి.",
        "dosage": "లీటరు నీటికి 2 గ్రాముల మంకోజెబ్ మందు కలపాలి.",
        "medicine": "మంకోజెబ్ (Mancozeb) అనే మందును వాడాలి.",
        "healthy_med": "ఏ మందు వాడాల్సిన అవసరం లేదు."
    },
    "en": {
        "spray": "Spraying means mixing medicine in water and misting it over plant leaves using a sprayer.",
        "cure": "Yes, removing affected leaves and spraying every 7 days will cure the disease.",
        "healthy_cure": "This plant is already healthy with no disease.",
        "disease_name": "This leaf has Leaf Spot disease.",
        "healthy_name": "This plant is completely healthy with no disease.",
        "days": "Spray once every 7 days for 2 to 3 times.",
        "when": "Spray in the early morning or late evening.",
        "dosage": "Mix 2 grams of Mancozeb in 1 liter of water.",
        "medicine": "You should use Mancozeb medicine.",
        "healthy_med": "No medicine is needed."
    },
    "hi": {
        "spray": "छिड़काव का मतलब दवा को पानी में मिलाकर स्प्रेयर से पत्तियों पर हल्की फुहार डालना है।",
        "cure": "हाँ, खराब पत्तों को हटाकर हर 7 दिन में दवा छिड़कने से रोग ठीक हो जाएगा।",
        "healthy_cure": "यह पौधा पहले से ही स्वस्थ है।",
        "disease_name": "इस पत्ते में पत्ती धब्बा रोग लगा है।",
        "healthy_name": "यह पौधा पूरी तरह स्वस्थ है, कोई रोग नहीं है।",
        "days": "इस दवा को हर 7 दिन में एक बार, 2 से 3 बार डालें।",
        "when": "सुबह धूप निकलने से पहले या शाम के समय छिड़काव करें।",
        "dosage": "प्रति लीटर पानी में 2 ग्राम मैनकोज़ेब मिलाएं।",
        "medicine": "आपको मैनकोज़ेब (Mancozeb) दवा का उपयोग करना चाहिए।",
        "healthy_med": "किसी दवा की जरूरत नहीं है।"
    },
    "ta": {
        "spray": "தெளித்தல் என்பது மருந்தை தண்ணீரில் கலந்து தெளிப்பான் மூலம் இலைகளில் அடிப்பதாகும்.",
        "cure": "ஆம், பாதிக்கப்பட்ட இலைகளை அகற்றி 7 நாட்களுக்கு ஒருமுறை மருந்து தெளித்தால் நோய் குணமாகும்.",
        "healthy_cure": "இந்தச் செடி ஏற்கனவே ஆரோக்கியமாக உள்ளது.",
        "disease_name": "இந்த இலையில் இலைப்புள்ளி நோய் உள்ளது.",
        "healthy_name": "இந்தச் செடி மிகவும் ஆரோக்கியமாக உள்ளது, எந்த நோயும் இல்லை.",
        "days": "இந்த மருந்தை 7 நாட்களுக்கு ஒருமுறை 2 முதல் 3 முறை தெளிக்கவும்.",
        "when": "காலை அல்லது மாலை வேளைகளில் மருந்து தெளிக்க வேண்டும்.",
        "dosage": "ஒரு லிட்டர் தண்ணீரில் 2 கிராம் மேன்கோசெப் கலக்கவும்.",
        "medicine": "மேன்கோசெப் (Mancozeb) மருந்தைப் பயன்படுத்த வேண்டும்.",
        "healthy_med": "மருந்து எதுவும் தேவையில்லை."
    },
    "kn": {
        "spray": "ಸಿಂಪಡಿಸುವುದು ಎಂದರೆ ಔಷಧಿಯನ್ನು ನೀರಿನಲ್ಲಿ ಬೆರೆಸಿ ಸ್ಪ್ರೇಯರ್ ಮೂಲಕ ಎಲೆಗಳ ಮೇಲೆ ಸಿಂಪಡಿಸುವುದು.",
        "cure": "ಹೌದು, ಹಾಳಾದ ಎಲೆಗಳನ್ನು ತೆಗೆದು 7 ದಿನಗಳಿಗೊಮ್ಮೆ ಔಷಧಿ ಸಿಂಪಡಿಸಿದರೆ ರೋಗ ಗುಣವಾಗುತ್ತದೆ.",
        "healthy_cure": "ಈ ಗಿಡ ಈಗಾಗಲೇ ಆರೋಗ್ಯವಾಗಿದೆ.",
        "disease_name": "ಈ ಎಲೆಗೆ ಎಲೆ ಚುಕ್ಕೆ ರೋಗ ತಗುಲಿದೆ.",
        "healthy_name": "ಈ ಗಿಡ ಸಂಪೂರ್ಣವಾಗಿ ಆರೋಗ್ಯವಾಗಿದೆ, ಯಾವುದೇ ರೋಗವಿಲ್ಲ.",
        "days": "ಈ ಔಷಧಿಯನ್ನು 7 ದಿನಗಳಿಗೊಮ್ಮೆ 2 ರಿಂದ 3 ಬಾರಿ ಬಳಸಿ.",
        "when": "ಬೆಳಿಗ್ಗೆ ಬಿಸಿಲು ಬರುವ ಮೊದಲು ಅಥವಾ ಸಂಜೆ ವೇಳೆ ಸಿಂಪಡಿಸಿ.",
        "dosage": "ಪ್ರತಿ ಲೀಟರ್ ನೀರಿಗೆ 2 ಗ್ರಾಂ ಮ್ಯಾಂಕೋಜೆಬ್ ಬೆರೆಸಿ.",
        "medicine": "ಮ್ಯಾಂಕೋಜೆಬ್ (Mancozeb) ಔಷಧಿಯನ್ನು ಬಳಸಬೇಕು.",
        "healthy_med": "ಯಾವುದೇ ಔಷಧಿ ಅಗತ್ಯವಿಲ್ಲ."
    }
}

@st.cache_resource
def load_model():
    return pipeline("image-classification", model="wellCh4n/tomato-leaf-disease-classification-resnet50")

def get_exact_reply(q_raw, is_healthy, code):
    db = QA_DB[code]
    q = q_raw.lower()
    if any(w in q for w in ["పిచికారీ", "pichkari", "spray", "spraying", "छिड़काव", "தெளி", "ಸಿಂಪಡ"]):
        return db["spray"]
    if any(w in q for w in ["పోతదా", "తగ్గుతుందా", "తగ్గుద్దా", "cure", "recover", "heal", "go away", "ठीक", "குண", "ಗುಣ"]):
        return db["healthy_cure"] if is_healthy else db["cure"]
    if any(w in q for w in ["రోగం", "వ్యాధి", "జబ్బు", "disease", "problem", "रोग", "நோய்", "ರೋಗ"]):
        return db["healthy_name"] if is_healthy else db["disease_name"]
    if any(w in q for w in ["రోజులు", "ఎన్ని సార్లు", "days", "how many", "often", "दिन", "நாட்கள்", "ದಿನ"]):
        return db["healthy_med"] if is_healthy else db["days"]
    if any(w in q for w in ["ఎప్పుడు", "సమయం", "when", "time", "कब", "எப்போது", "ಯಾವಾಗ"]):
        return db["healthy_med"] if is_healthy else db["when"]
    if any(w in q for w in ["ఎంత", "మోతాదు", "నీళ్లు", "dosage", "mix", "water", "much", "कितना", "எவ்வளவு", "ಎಷ್ಟು"]):
        return db["healthy_med"] if is_healthy else db["dosage"]
    return db["healthy_med"] if is_healthy else db["medicine"]

def speak_audio(txt, code):
    fp = io.BytesIO()
    gTTS(text=txt, lang=code).write_to_fp(fp)
    st.audio(fp.getvalue(), format="audio/mp3")

img_file = st.file_uploader("1. Upload tomato leaf photo:", type=["jpg", "jpeg", "png"])
choice = st.radio("Select Language:", list(LANGS.keys()), horizontal=True)
code, locale = LANGS[choice]

is_healthy = False
if img_file:
    img = Image.open(img_file).convert("RGB")
    st.image(img, width=280)
    res = load_model()(img)[0]
    label = res["label"].replace("_", " ")
    st.success(f"Detected: {label} ({res['score']*100:.1f}%)")
    is_healthy = "healthy" in label.lower()
    state_key = "healthy" if is_healthy else "disease"
    msg = FULL_DIAG_DB[state_key][code]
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

c1, c2 = st.columns([5, 1.2])
with c1:
    q = st.text_input("Your Question:", value=q_txt)
with c2:
    st.write("")
    st.write("")
    ask_clicked = st.button("🔍 Ask", use_container_width=True)

if (ask_clicked or q.strip()) and q.strip():
    ans_local = get_exact_reply(q, is_healthy, code)
    st.success(ans_local)
    speak_audio(ans_local, code)
