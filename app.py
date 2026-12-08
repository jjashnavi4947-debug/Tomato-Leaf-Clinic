import streamlit as st
from PIL import Image
import numpy as np
from gtts import gTTS
import speech_recognition as sr
import io, re

st.set_page_config(page_title="Tomato Leaf Clinic", page_icon="🍅")
st.title("🍅 Tomato Leaf Clinic — AI Classifier & Voice Doctor")

if "rid" not in st.session_state: st.session_state.rid = 0
def reset_all(): st.session_state.rid += 1

LANGS = {"English": ("en", "en-IN"), "Telugu": ("te", "te-IN"), "Hindi": ("hi", "hi-IN"), "Tamil": ("ta", "ta-IN"), "Kannada": ("kn", "kn-IN")}

GUIDE = {
    "Tomato - Bacterial Spot": {
        "en": ("Tomato Bacterial Spot", "Copper Oxychloride", "This leaf has Tomato Bacterial Spot. Mix Copper Oxychloride (2-3g per liter of water) and spray every 7-10 days for 2-3 times."),
        "te": ("టమాటో బాక్టీరియల్ స్పాట్", "కాపర్ ఆక్సీక్లోరైడ్", "ఈ ఆకుకు టమాటో బాక్టీరియల్ స్పాట్ తెగులు సోకింది. దీనికి కాపర్ ఆక్సీక్లోరైడ్ మందును లీటరు నీటికి 2-3 గ్రాములు కలిపి 7-10 రోజులకు ఒకసారి 2-3 సార్లు పిచికారీ చేయాలి."),
        "hi": ("टमाटर बैक्टीरियल स्पॉट", "कॉपर ऑक्सीक्लोराइड", "इस पत्ते में टमाटर बैक्टीरियल स्पॉट रोग है। कॉपर ऑक्सीक्लोराइड 2-3 ग्राम प्रति लीटर पानी में मिलाकर हर 7-10 दिन में 2-3 बार छिड़काव करें।"),
        "ta": ("தக்காளி பாக்டீரியல் ஸ்பாட்", "காப்பர் ஆக்ஸிகுளோரைடு", "இந்த இலையில் தக்காளி பாக்டீரியல் ஸ்பாட் நோய் உள்ளது. காப்பர் ஆக்ஸிகுளோரைடு 2-3 கிராம் 1 லிட்டர் தண்ணீரில் கலந்து 7-10 நாட்களுக்கு ஒருமுறை 2-3 முறை தெளிக்கவும்."),
        "kn": ("ಟೊಮೆಟೊ ಬ್ಯಾಕ್ಟೀರಿಯಲ್ ಸ್ಪಾಟ್", "ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್", "ಈ ಎಲೆಗೆ ಟೊಮೆಟೊ ಬ್ಯಾಕ್ಟೀರಿಯಲ್ ಸ್ಪಾಟ್ ರೋಗ ತಗುಲಿದೆ. ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ 2-3 ಗ್ರಾಂ 1 ಲೀಟರ್ ನೀರಿಗೆ ಬೆರೆಸಿ 7-10 ದಿನಗಳಿಗೊಮ್ಮೆ 2-3 ಬಾರಿ ಸಿಂಪಡಿಸಿ.")
    },
    "Tomato - Early Blight": {
        "en": ("Tomato Early Blight", "Mancozeb 75% WP", "This leaf has Tomato Early Blight. Mix Mancozeb 75% WP (2g per liter of water) and spray every 7-10 days for 2-3 times."),
        "te": ("టమాటో ఎర్లీ బ్లైట్", "మంకోజెబ్ 75% WP", "ఈ ఆకుకు టమాటో ఎర్లీ బ్లైట్ తెగులు సోకింది. దీనికి మంకోజెబ్ 75% WP మందును లీటరు నీటికి 2 గ్రాములు కలిపి 7-10 రోజులకు ఒకసారి 2-3 సార్లు పిచికారీ చేయాలి."),
        "hi": ("टमाटर अर्ली ब्लाइट", "मैनकोज़ेब 75% WP", "इस पत्ते में अर्ली ब्लाइट रोग है। मैनकोज़ेब 75% WP 2 ग्राम प्रति लीटर पानी में मिलाकर हर 7-10 दिन में 2-3 बार छिड़काव करें।"),
        "ta": ("தக்காளி ஏர்லி பிளைட்", "மேன்கோசெப் 75% WP", "இந்த இலையில் ஏர்லி பிளைட் நோய் உள்ளது. மேன்கோசெப் 75% WP 2 கிராம் 1 லிட்டர் தண்ணீரில் கலந்து 7-10 நாட்களுக்கு ஒருமுறை 2-3 முறை தெளிக்கவும்."),
        "kn": ("ಟೊಮೆಟೊ ಅರ್ಲಿ ಬ್ಲೈಟ್", "ಮ್ಯಾಂಕೋಜೆಬ್ 75% WP", "ಈ ಎಲೆಗೆ ಅರ್ಲಿ ಬ್ಲೈಟ್ ರೋಗ ತಗುಲಿದೆ. ಮ್ಯಾಂಕೋಜೆಬ್ 75% WP 2 ಗ್ರಾಂ 1 ಲೀಟರ್ ನೀರಿಗೆ ಬೆರೆಸಿ 7-10 ದಿನಗಳಿಗೊಮ್ಮೆ 2-3 ಬಾರಿ ಸಿಂಪಡಿಸಿ.")
    },
    "Tomato - Late Blight": {
        "en": ("Tomato Late Blight", "Chlorothalonil or Metalaxyl", "This leaf has Tomato Late Blight. Apply Chlorothalonil or Metalaxyl (2g per liter of water) every 7-10 days for 2-3 times."),
        "te": ("టమాటో లేట్ బ్లైట్", "క్లోరోథలోనిల్ లేదా మెటలాక్సిల్", "ఈ ఆకుకు టమాటో లేట్ బ్లైట్ తెగులు సోకింది. దీనికి క్లోరోథలోనిల్ లేదా మెటలాక్సిల్ మందును లీటరు నీటికి 2 గ్రాములు కలిపి 7-10 రోజులకు ఒకసారి పిచికారీ చేయాలి."),
        "hi": ("टमाटर लेट ब्लाइट", "क्लोरोथालोनिल या मेटलैक्सिल", "इस पत्ते में लेट ब्लाइट रोग है। क्लोरोथालोनिल या मेटलैक्सिल 2 ग्राम प्रति लीटर पानी में मिलाकर हर 7-10 दिन में छिड़काव करें।"),
        "ta": ("தக்காளி லேட் பிளைட்", "குளோரோதலோனில் அல்லது மெட்டலாக்ஸில்", "இந்த இலையில் லேட் பிளைட் நோய் உள்ளது. குளோரோதலோனில் அல்லது மெட்டலாக்ஸில் 2 கிராம் 1 லிட்டர் தண்ணீரில் கலந்து 7-10 நாட்களுக்கு ஒருமுறை தெளிக்கவும்."),
        "kn": ("ಟೊಮೆಟೊ ಲೇಟ್ ಬ್ಲೈಟ್", "ಕ್ಲೋರೋಥಲೋನಿಲ್ ಅಥವಾ ಮೆಟಾಲಾಕ್ಸಿಲ್", "ಈ ಎಲೆಗೆ ಟೊಮೆಟೊ ಲೇಟ್ ಬ್ಲೈಟ್ ರೋಗ ತಗುಲಿದೆ. ಕ್ಲೋರೋಥಲೋನಿಲ್ ಅಥವಾ ಮೆಟಾಲಾಕ್ಸಿಲ್ 2 ಗ್ರಾಂ 1 ಲೀಟರ್ ನೀರಿಗೆ ಬೆರೆಸಿ 7-10 ದಿನಗಳಿಗೊಮ್ಮೆ ಸಿಂಪಡಿಸಿ.")
    },
    "Tomato - Healthy": {
        "en": ("Healthy Tomato Plant", "No medicine needed", "This tomato plant is completely healthy with no disease. No medicine is needed, just continue regular daily watering."),
        "te": ("ఆరోగ్యకరమైన టమాటో మొక్క", "ఏ మందు అవసరం లేదు", "ఈ మొక్క పూర్తిగా ఆరోగ్యంగా ఉంది, ఏ రోగమూ లేదు. దీనికి ఎలాంటి మందులు వాడాల్సిన అవసరం లేదు, మామూలుగా రోజూ నీళ్లు పోసుకుంటే చాలు."),
        "hi": ("स्वस्थ टमाटर का पौधा", "किसी दवा की जरूरत नहीं है", "यह टमाटर का पौधा पूरी तरह स्वस्थ है, कोई रोग नहीं है। किसी दवा की जरूरत नहीं है, बस नियमित पानी देते रहें।"),
        "ta": ("ஆரோக்கியமான தக்காளி செடி", "மருந்து தேவையில்லை", "இந்த தக்காளி செடி மிகவும் ஆரோக்கியமாக உள்ளது, எந்த நோயும் இல்லை. மருந்து தேவையில்லை, வழக்கம்போல் தண்ணீர் ஊற்றவும்."),
        "kn": ("ಆರೋಗ್ಯಕರ ಟೊಮೆಟೊ ಗಿಡ", "ಯಾವುದೇ ಔಷಧಿ ಅಗತ್ಯವಿಲ್ಲ", "ಈ ಟೊಮೆಟೊ ಗಿಡ ಸಂಪೂರ್ಣವಾಗಿ ಆರೋಗ್ಯವಾಗಿದೆ, ಯಾವುದೇ ರೋಗವಿಲ್ಲ. ಔಷಧಿ ಅಗತ್ಯವಿಲ್ಲ, ಪ್ರತಿದಿನ ನೀರು ಹಾಕಿದರೆ ಸಾಕು.")
    }
}

QA_LANG = {
    "en": ("Spraying means mixing medicine in water and misting it on leaves.", "This plant is healthy with no disease.", "This plant is healthy, no medicine is needed.", "Yes, spraying on time will cure the disease.", "Detected disease: {d}.", "Spray every 7 to 10 days for 2 to 3 times.", "Spray in the early morning or late evening.", "Mix 2 to 3 grams per liter of water.", "Use {m} medicine."),
    "te": ("పిచికారీ అంటే నీటిలో మందు కలిపి స్ప్రేయర్ ద్వారా మొక్కల ఆకులపై చల్లడం.", "ఈ మొక్క ఆరోగ్యంగా ఉంది, ఏ జబ్బూ లేదు.", "ఈ మొక్క ఆరోగ్యంగా ఉంది, ఏ మందు వాడాల్సిన అవసరం లేదు.", "అవును, సమయానికి మందు పిచికారీ చేస్తే జబ్బు పూర్తిగా తగ్గిపోతుంది.", "ఈ ఆకుకు {d} తెగులు సోకింది.", "ఈ మందును 7 నుండి 10 రోజులకు ఒకసారి, 2 నుండి 3 సార్లు వాడాలి.", "ఉదయం పూట ఎండ రాకముందు లేదా సాయంత్రం వేళల్లో వాడాలి.", "లీటరు నీటికి 2 నుండి 3 గ్రాముల మందు కలపాలి.", "{m} మందును వాడాలి."),
    "hi": ("छिड़काव का मतलब दवा को पानी में मिलाकर स्प्रेयर से पत्तियों पर डालना है।", "यह पौधा पूरी तरह स्वस्थ है, कोई रोग नहीं है।", "यह पौधा स्वस्थ है, किसी दवा की जरूरत नहीं है।", "हाँ, समय पर दवा छिड़कने से रोग ठीक हो जाएगा।", "इस पत्ते में {d} रोग लगा है।", "इस दवा को हर 7 से 10 दिन में, 2 से 3 बार डालें।", "सुबह या शाम के समय छिड़काव करें।", "प्रति लीटर पानी में 2 से 3 ग्राम दवा मिलाएं।", "{m} दवा का उपयोग करें।"),
    "ta": ("தெளித்தல் என்பது மருந்தை தண்ணீரில் கலந்து தெளிப்பான் மூலம் இலைகளில் அடிப்பதாகும்.", "இந்தச் செடி ஆரோக்கியமாக உள்ளது, எந்த நோயும் இல்லை.", "இந்தச் செடி ஆரோக்கியமாக உள்ளது, மருந்து தேவையில்லை.", "ஆம், சரியான நேரத்தில் மருந்து தெளித்தால் நோய் குணமாகும்.", "இந்த இலையில் {d} நோய் உள்ளது.", "இந்த மருந்தை 7 முதல் 10 நாட்களுக்கு ஒருமுறை 2 முதல் 3 முறை தெளிக்கவும்.", "காலை அல்லது மாலை வேளைகளில் தெளிக்கவும்.", "1 லிட்டர் தண்ணீரில் 2 முதல் 3 கிராம் கலக்கவும்.", "{m} மருந்தைப் பயன்படுத்தவும்."),
    "kn": ("ಸಿಂಪಡಿಸುವುದು ಎಂದರೆ ಔಷಧಿಯನ್ನು ನೀರಿನಲ್ಲಿ ಬೆರೆಸಿ ಸ್ಪ್ರೇಯರ್ ಮೂಲಕ ಎಲೆಗಳ ಮೇಲೆ ಸಿಂಪಡಿಸುವುದು.", "ಈ ಗಿಡ ಆರೋಗ್ಯವಾಗಿದೆ, ಯಾವುದೇ ರೋಗವಿಲ್ಲ.", "ಈ ಗಿಡ ಆರೋಗ್ಯವಾಗಿದೆ, ಯಾವುದೇ ಔಷಧಿ ಅಗತ್ಯವಿಲ್ಲ.", "ಹೌದು, ಸರಿಯಾದ ಸಮಯಕ್ಕೆ ಔಷಧಿ ಸಿಂಪಡಿಸಿದರೆ ರೋಗ ಗುಣವಾಗುತ್ತದೆ.", "ಈ ಎಲೆಗೆ {d} ರೋಗ ತಗುಲಿದೆ.", "ಈ ಔಷಧಿಯನ್ನು 7 ರಿಂದ 10 ದಿನಗಳಿಗೊಮ್ಮೆ 2 ರಿಂದ 3 ಬಾರಿ ಬಳಸಿ.", "ಬೆಳಿಗ್ಗೆ ಅಥವಾ ಸಂಜೆ ವೇಳೆ ಸಿಂಪಡಿಸಿ.", "1 ಲೀಟರ್ ನೀರಿಗೆ 2 ರಿಂದ 3 ಗ್ರಾಂ ಬೆರೆಸಿ.", "{m} ಔಷಧಿಯನ್ನು ಬಳಸಿ.")
}

LABELS = {"en": ("Predicted Status:", "Detected Disease:"), "te": ("గుర్తించిన స్థితి:", "గుర్తించిన వ్యాధి:"), "hi": ("पौधे की स्थिति:", "पहचाना गया रोग:"), "ta": ("கண்டறியப்பட்ட நிலை:", "கண்டறியப்பட்ட நோய்:"), "kn": ("ಪತ್ತೆಯಾದ ಸ್ಥಿತಿ:", "ಪತ್ತೆಯಾದ ರೋಗ:")}

def fix_stt_text(txt):
    return re.sub(r'పిచ్చ\s*కర్రీ|పిచ్చి\s*కర్రీ|పిచికారి|పిచ్చికారి', 'పిచికారీ', txt) if txt else txt

def speak(txt, code):
    fp = io.BytesIO()
    gTTS(text=txt, lang=code).write_to_fp(fp)
    st.audio(fp.getvalue(), format="audio/mp3")

def get_reply(q_raw, pred, code):
    d_name, d_med, _ = GUIDE[pred][code]
    t = QA_LANG[code]
    q = q_raw.lower()
    if any(w in q for w in ["పిచికారీ", "పిచ్చ కర్రీ", "spray", "छिड़काव", "தெளி", "ಸಿಂಪಡ"]): return t[0]
    if pred == "Tomato - Healthy": return t[1] if any(w in q for w in ["రోగం", "వ్యాధి", "జబ్బు", "పేరు", "disease", "name", "रोग", "நோய்", "ರೋಗ"]) else t[2]
    if any(w in q for w in ["పోతదా", "తగ్గు", "cure", "heal", "సరి", "ठीक", "குண", "ಗುಣ"]): return t[3]
    if any(w in q for w in ["రోగం", "వ్యాధి", "జబ్బు", "పేరు", "disease", "name", "रोग", "நோய்", "ರೋಗ"]): return t[4].format(d=d_name)
    if any(w in q for w in ["రోజులు", "ఎన్ని", "days", "दिन", "நாட்கள்", "ದಿನ"]): return t[5]
    if any(w in q for w in ["ఎప్పుడు", "సమయం", "when", "time", "कब", "எப்போது", "ಯಾವಾಗ"]): return t[6]
    if any(w in q for w in ["ఎంత", "మోతాదు", "నీళ్లు", "dosage", "water", "कितना", "எவ்வளவு", "ಎಷ್ಟು"]): return t[7]
    return t[8].format(m=d_med)

def classify_leaf(arr):
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gp = np.sum((g > r + 8) & (g > b + 8) & (g > 35)) / 16384
    yp = np.sum((r > 135) & (g > 125) & (b < 90) & (np.abs(r - g) < 50)) / 16384
    bp = np.sum((r > g + 12) & (g > b) & (r < 175) & (g > 25)) / 16384
    tp = np.sum((r > 125) & (g > 105) & (b > 65) & (r > g + 8) & (g > b + 15)) / 16384
    dp = np.sum((r < 55) & (g < 55) & (b < 55)) / 16384
    if gp > 0.58 and bp < 0.04 and yp < 0.04 and dp < 0.08: return "Tomato - Healthy"
    if tp > 0.04 or (bp > 0.05 and yp > 0.012) or bp > 0.25: return "Tomato - Late Blight"
    if bp > 0.04 or dp > 0.08: return "Tomato - Early Blight"
    return "Tomato - Bacterial Spot"

up = st.file_uploader("1. Upload Tomato Leaf Image (JPG/PNG):", type=["jpg", "jpeg", "png"])
code, locale = LANGS[st.radio("Select Language:", list(LANGS.keys()), horizontal=True)]
pred = "Tomato - Early Blight"

if up:
    img = Image.open(up).convert("RGB")
    st.image(img, caption="Uploaded Leaf", width=280)
    pred = classify_leaf(np.array(img.resize((128, 128)), dtype=np.float32))
    d_name, d_med, full_msg = GUIDE[pred][code]
    h_lbl, d_lbl = LABELS[code]
    (st.success(f"**{h_lbl}** {d_name}") if pred == "Tomato - Healthy" else st.error(f"**{d_lbl}** {d_name}"))
    st.info(full_msg)
    speak(full_msg, code)

st.divider()
st.subheader("2. Ask AI Doctor (Voice or Text)")
audio = st.audio_input("Click mic -> wait 1 sec -> speak clearly -> stop:", key=f"mic_{st.session_state.rid}_{code}")
q_txt = ""
if audio:
    rec = sr.Recognizer()
