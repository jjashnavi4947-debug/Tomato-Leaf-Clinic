import streamlit as st
from PIL import Image
from transformers import pipeline
from gtts import gTTS
import speech_recognition as sr
import io

st.set_page_config(page_title="Tomato Leaf Clinic", page_icon="🍅")
st.title("🍅 Tomato Leaf Clinic — Voice & Multilingual AI")

if "rid" not in st.session_state: st.session_state.rid = 0
def reset_all(): st.session_state.rid += 1

LANGS = {"English": ("en", "en-IN"), "Telugu": ("te", "te-IN"), "Hindi": ("hi", "hi-IN"), "Tamil": ("ta", "ta-IN"), "Kannada": ("kn", "kn-IN")}

DISEASE_NAMES_TE = {
    "septoria": "సెప్టోరియా లీఫ్ స్పాట్ (Septoria Leaf Spot)",
    "early": "ఎర్లీ బ్లైట్ / ముందస్తు ఆకు మాడు తెగులు (Early Blight)",
    "late": "లేట్ బ్లైట్ / ఆలస్యపు ఆకు మాడు తెగులు (Late Blight)",
    "bacterial": "బాక్టీరియల్ స్పాట్ (Bacterial Spot)",
    "mold": "లీఫ్ మోల్డ్ / ఆకు బూజు తెగులు (Leaf Mold)",
    "spider": "స్పైడర్ మైట్స్ / ఎర్ర నల్లి పురుగు (Spider Mites)",
    "target": "టార్గెట్ స్పాట్ (Target Spot)",
    "curl": "ఎల్లో లీఫ్ కర్ల్ వైరస్ / ఆకు ముడత తెగులు (Yellow Leaf Curl Virus)",
    "mosaic": "మొజాయిక్ వైరస్ (Mosaic Virus)"
}

def get_te_disease(lbl):
    low = lbl.lower()
    for k, v in DISEASE_NAMES_TE.items():
        if k in low: return v
    return f"ఆకు మచ్చ తెగులు ({lbl})"

DIAG = {
    "healthy": {
        "te": "ఈ మొక్క పూర్తిగా ఆరోగ్యంగా ఉంది, ఏ రోగమూ లేదు. దీనికి ఎలాంటి మందులు వాడాల్సిన అవసరం లేదు, మామూలుగా రోజూ నీళ్లు పోసుకుంటే చాలు.",
        "en": "This plant is completely healthy with no disease. No medicine is needed, just continue regular daily watering.",
        "hi": "यह पौधा पूरी तरह स्वस्थ है, कोई रोग नहीं है। किसी दवा की जरूरत नहीं है, बस नियमित पानी दें।",
        "ta": "இந்தச் செடி மிகவும் ஆரோக்கியமாக உள்ளது, எந்த நோயும் இல்லை. மருந்து தேவையில்லை, தினமும் தண்ணீர் ஊற்றவும்.",
        "kn": "ಈ ಗಿಡ ಸಂಪೂರ್ಣವಾಗಿ ಆರೋಗ್ಯವಾಗಿದೆ, ಯಾವುದೇ ರೋಗವಿಲ್ಲ. ಔಷಧಿ ಅಗತ್ಯವಿಲ್ಲ, ಪ್ರತಿದಿನ ನೀರು ಹಾಕಿ."
    },
    "disease": {
        "en": "Mix 2g of Mancozeb in 1 liter of water and spray on leaves once every 7 days for 2 to 3 times in morning or evening.",
        "hi": "प्रति लीटर पानी में 2 ग्राम मैनकोज़ेब मिलाकर पत्तों पर हर 7 दिन में एक बार, 2 से 3 बार सुबह या शाम छिड़काव करें।",
        "ta": "1 லிட்டர் தண்ணீரில் 2 கிராம் மேன்கோசெப் கலந்து 7 நாட்களுக்கு ஒருமுறை 2 முதல் 3 முறை காலை அல்லது மாலையில் தெளிக்கவும்.",
        "kn": "1 ಲೀಟರ್ ನೀರಿಗೆ 2 ಗ್ರಾಂ ಮ್ಯಾಂಕೋಜೆಬ್ ಬೆರೆಸಿ 7 ದಿನಗಳಿಗೊಮ್ಮೆ 2 ರಿಂದ 3 ಬಾರಿ ಬೆಳಿಗ್ಗೆ ಅಥವಾ ಸಂಜೆ ಸಿಂಪಡಿಸಿ."
    }
}

QA = {
    "te": ("పిచికారీ అంటే నీటిలో మందు కలిపి స్ప్రేయర్ ద్వారా మొక్కల ఆకులపై చల్లడం.", "అవును, 7 రోజులకు ఒకసారి మందు పిచికారీ చేస్తే జబ్బు పూర్తిగా తగ్గిపోతుంది.", "ఈ మందును 7 రోజులకు ఒకసారి చొప్పున 2 నుండి 3 సార్లు వాడాలి.", "ఉదయం పూట ఎండ రాకముందు లేదా సాయంత్రం వేళల్లో వాడాలి.", "లీటరు నీటికి 2 గ్రాముల మంకోజెబ్ మందు కలపాలి.", "మంకోజెబ్ (Mancozeb) అనే మందును వాడాలి.", "ఈ మొక్క ఆరోగ్యంగా ఉంది, ఏ మందు అవసరం లేదు."),
    "en": ("Spraying means mixing medicine in water and misting it on leaves.", "Yes, spraying every 7 days will cure the disease.", "Spray once every 7 days for 2 to 3 times.", "Spray in early morning or late evening.", "Mix 2g of Mancozeb in 1 liter of water.", "You should use Mancozeb medicine.", "Plant is healthy, no medicine needed."),
    "hi": ("छिड़काव का मतलब दवा को पानी में मिलाकर पत्तियों पर डालना है।", "हाँ, हर 7 दिन में दवा छिड़कने से रोग ठीक हो जाएगा।", "इस दवा को हर 7 दिन में एक बार, 2 से 3 बार डालें।", "सुबह या शाम के समय छिड़काव करें।", "प्रति लीटर पानी में 2 ग्राम मैनकोज़ेब मिलाएं।", "मैनकोज़ेब (Mancozeb) दवा का उपयोग करें।", "पौधा स्वस्थ है, दवा की जरूरत नहीं है।"),
    "ta": ("தெளித்தல் என்பது மருந்தை தண்ணீரில் கலந்து இலைகளில் அடிப்பதாகும்.", "ஆம், 7 நாட்களுக்கு ஒருமுறை மருந்து தெளித்தால் நோய் குணமாகும்.", "7 நாட்களுக்கு ஒருமுறை 2 முதல் 3 முறை தெளிக்கவும்.", "காலை அல்லது மாலை வேளைகளில் தெளிக்கவும்.", "1 லிட்டர் தண்ணீரில் 2 கிராம் மேன்கோசெப் கலக்கவும்.", "மேன்கோசெப் (Mancozeb) மருந்தைப் பயன்படுத்தவும்.", "செடி ஆரோக்கியமாக உள்ளது, மருந்து தேவையில்லை."),
    "kn": ("ಸಿಂಪಡಿಸುವುದು ಎಂದರೆ ಔಷಧಿಯನ್ನು ನೀರಿನಲ್ಲಿ ಬೆರೆಸಿ ಎಲೆಗಳ ಮೇಲೆ ಸಿಂಪಡಿಸುವುದು.", "ಹೌದು, 7 ದಿನಗಳಿಗೊಮ್ಮೆ ಔಷಧಿ ಸಿಂಪಡಿಸಿದರೆ ರೋಗ ಗುಣವಾಗುತ್ತದೆ.", "7 ದಿನಗಳಿಗೊಮ್ಮೆ 2 ರಿಂದ 3 ಬಾರಿ ಬಳಸಿ.", "ಬೆಳಿಗ್ಗೆ ಅಥವಾ ಸಂಜೆ ವೇಳೆ ಸಿಂಪಡಿಸಿ.", "1 ಲೀಟರ್ ನೀರಿಗೆ 2 ಗ್ರಾಂ ಮ್ಯಾಂಕೋಜೆಬ್ ಬೆರೆಸಿ.", "ಮ್ಯಾಂಕೋಜೆಬ್ (Mancozeb) ಔಷಧಿಯನ್ನು ಬಳಸಿ.", "ಗಿಡ ಆರೋಗ್ಯವಾಗಿದೆ, ಔಷಧಿ ಅಗತ್ಯವಿಲ್ಲ.")
}

@st.cache_resource
def load_model():
    return pipeline("image-classification", model="wellCh4n/tomato-leaf-disease-classification-resnet50")

def get_reply(q_raw, healthy, code, lbl):
    t = QA[code]
    q = q_raw.lower()
    if any(w in q for w in ["పిచికారీ", "pichkari", "spray", "छिड़काव", "தெளி", "ಸಿಂಪಡ"]): return t[0]
    if healthy: return t[6]
    if any(w in q for w in ["పోతదా", "తగ్గు", "cure", "heal", "ठीक", "குண", "ಗುಣ"]): return t[1]
    if any(w in q for w in ["రోగం", "వ్యాధి", "జబ్బు", "disease", "रोग", "நோய்", "ರೋಗ"]):
        return f"ఈ ఆకుకు {get_te_disease(lbl)} తెగులు సోకింది." if code == "te" else f"This leaf has {lbl}."
    if any(w in q for w in ["రోజులు", "ఎన్ని", "days", "how many", "दिन", "நாட்கள்", "ದಿನ"]): return t[2]
    if any(w in q for w in ["ఎప్పుడు", "సమయం", "when", "time", "कब", "எப்போது", "ಯಾವಾಗ"]): return t[3]
    if any(w in q for w in ["ఎంత", "మోతాదు", "నీళ్లు", "dosage", "water", "कितना", "எவ்வளவு", "ಎಷ್ಟು"]): return t[4]
    return t[5]

def speak(txt, code):
    fp = io.BytesIO()
    gTTS(text=txt, lang=code).write_to_fp(fp)
    st.audio(fp.getvalue(), format="audio/mp3")

img_file = st.file_uploader("1. Upload tomato leaf photo:", type=["jpg", "jpeg", "png"])
code, locale = LANGS[st.radio("Select Language:", list(LANGS.keys()), horizontal=True)]
healthy = False
lbl = "Septoria Leaf Spot"

if img_file:
    img = Image.open(img_file).convert("RGB")
    st.image(img, width=280)
    res = load_model()(img)[0]
    lbl = res["label"].replace("_", " ")
    st.success(f"Detected: {lbl} ({res['score']*100:.1f}%)")
    healthy = "healthy" in lbl.lower()
    if healthy:
        msg = DIAG["healthy"][code]
    elif code == "te":
        msg = f"ఈ ఆకుకు {get_te_disease(lbl)} తెగులు సోకింది. దీనికి మంకోజెబ్ (Mancozeb) మందును లీటరు నీటికి 2 గ్రాములు కలిపి ఆకులపై పిచికారీ చేయాలి. ఈ మందును 7 రోజులకు ఒకసారి చొప్పున 2 నుండి 3 సార్లు ఉదయం లేదా సాయంత్రం వాడాలి."
    else:
        msg = f"Detected: {lbl}. {DIAG['disease'][code]}"
    st.info(msg)
    speak(msg, code)

st.divider()
st.subheader("2. Ask AI Doctor by Voice or Text")
audio = st.audio_input("Click mic -> wait 1 sec -> speak clearly -> stop:", key=f"mic_{st.session_state.rid}_{code}")
q_txt = ""
if audio:
    r = sr.Recognizer()
    r.pause_threshold = 1.5
    try:
        with sr.AudioFile(io.BytesIO(audio.getvalue())) as src:
            r.adjust_for_ambient_noise(src, duration=0.3)
            q_txt = r.recognize_google(r.record(src), language=locale)
    except Exception: st.warning("Speak clearly again.")

c1, c2, c3 = st.columns([4.8, 1.2, 1.3])
q = c1.text_input("Your Question:", value=q_txt, key=f"q_{st.session_state.rid}_{hash(q_txt)}")
c2.write(""); c2.write("")
ask_btn = c2.button("🔍 Ask", use_container_width=True)
c3.write(""); c3.write("")
c3.button("🔄 Reset", on_click=reset_all, use_container_width=True)

if (ask_btn or q.strip()) and q.strip():
    ans = get_reply(q, healthy, code, lbl)
    st.success(ans)
    speak(ans, code)
