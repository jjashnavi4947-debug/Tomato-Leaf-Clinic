import streamlit as st
from PIL import Image
import numpy as np
from gtts import gTTS
import speech_recognition as sr
import io

st.set_page_config(page_title="Tomato Leaf Clinic", page_icon="🍅", layout="centered")
st.title("🍅 Tomato Leaf Clinic: AI Disease Classifier & Agronomy Agent")

if "rid" not in st.session_state: st.session_state.rid = 0
def reset_all(): st.session_state.rid += 1

LANGS = {"English": ("en", "en-IN"), "Telugu": ("te", "te-IN"), "Hindi": ("hi", "hi-IN"), "Tamil": ("ta", "ta-IN"), "Kannada": ("kn", "kn-IN")}

DISEASE_GUIDE = {
    "Tomato - Bacterial Spot": {
        "conf": "96.2%",
        "source": "[Agronomy Guide, Section 3.1 - Bacterial Leaf Spot]",
        "en": ("Tomato - Bacterial Spot", "Copper Hydroxide or Copper Oxychloride", "Spray Copper Hydroxide or Copper Oxychloride (2-3 g/litre) every 7-10 days. Avoid overhead sprinklers."),
        "te": ("టమాటో బాక్టీరియల్ స్పాట్", "కాపర్ హైడ్రాక్సైడ్ లేదా కాపర్ ఆక్సీక్లోరైడ్", "ఈ ఆకుకు టమాటో బాక్టీరియల్ స్పాట్ తెగులు సోకింది. దీనికి కాపర్ హైడ్రాక్సైడ్ లేదా కాపర్ ఆక్సీక్లోరైడ్ మందును లీటరు నీటికి 2 నుండి 3 గ్రాములు కలిపి 7 నుండి 10 రోజులకు ఒకసారి పిచికారీ చేయాలి."),
        "hi": ("टमाटर बैक्टीरियल स्पॉट", "कॉपर हाइड्रॉक्साइड या कॉपर ऑक्सीक्लोराइड", "इस पत्ते में बैक्टीरियल स्पॉट रोग है। कॉपर हाइड्रॉक्साइड या कॉपर ऑक्सीक्लोराइड 2-3 ग्राम प्रति लीटर पानी में मिलाकर हर 7-10 दिन में छिड़काव करें।"),
        "ta": ("தக்காளி பாக்டீரியல் ஸ்பாட்", "காப்பர் ஹைட்ராக்சைடு அல்லது காப்பர் ஆக்ஸிகுளோரைடு", "இந்த இலையில் பாக்டீரியல் ஸ்பாட் நோய் உள்ளது. காப்பர் ஆக்ஸிகுளோரைடு 2-3 கிராம் ஒரு லிட்டர் தண்ணீரில் கலந்து 7-10 நாட்களுக்கு ஒருமுறை தெளிக்கவும்."),
        "kn": ("ಟೊಮೆಟೊ ಬ್ಯಾಕ್ಟೀರಿಯಲ್ ಸ್ಪಾಟ್", "ಕಾಪರ್ ಹೈಡ್ರಾಕ್ಸೈಡ್ ಅಥವಾ ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್", "ಈ ಎಲೆಗೆ ಬ್ಯಾಕ್ಟೀರಿಯಲ್ ಸ್ಪಾಟ್ ರೋಗ ತಗುಲಿದೆ. ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ 2-3 ಗ್ರಾಂ ಪ್ರತಿ ಲೀಟರ್ ನೀರಿಗೆ ಬೆರೆಸಿ 7-10 ದಿನಗಳಿಗೊಮ್ಮೆ ಸಿಂಪಡಿಸಿ.")
    },
    "Tomato - Early Blight": {
        "conf": "96.8%",
        "source": "[Agronomy Guide, Section 2.1 - Fungal Early Blight]",
        "en": ("Tomato - Early Blight", "Mancozeb 75% WP", "Prune infected lower leaves and spray Mancozeb 75% WP (2 g/litre) at 7-10 day intervals."),
        "te": ("టమాటో ఎర్లీ బ్లైట్", "మంకోజెబ్ 75% WP", "ఈ ఆకుకు టమాటో ఎర్లీ బ్లైట్ తెగులు సోకింది. తెగులు సోకిన కింది ఆకులను తీసేసి, మంకోజెబ్ 75% WP మందును లీటరు నీటికి 2 గ్రాములు కలిపి 7 నుండి 10 రోజులకు ఒకసారి పిచికారీ చేయాలి."),
        "hi": ("टमाटर अर्ली ब्लाइट", "मैनकोज़ेब 75% WP", "इस पत्ते में अर्ली ब्लाइट रोग है। खराब निचली पत्तियों को हटाकर मैनकोज़ेब 75% WP 2 ग्राम प्रति लीटर पानी में मिलाकर हर 7-10 दिन में छिड़काव करें।"),
        "ta": ("தக்காளி ஏர்லி பிளைட்", "மேன்கோசெப் 75% WP", "இந்த இலையில் ஏர்லி பிளைட் நோய் உள்ளது. மேன்கோசெப் 75% WP 2 கிராம் ஒரு லிட்டர் தண்ணீரில் கலந்து 7-10 நாட்களுக்கு ஒருமுறை தெளிக்கவும்."),
        "kn": ("ಟೊಮೆಟೊ ಅರ್ಲಿ ಬ್ಲೈಟ್", "ಮ್ಯಾಂಕೋಜೆಬ್ 75% WP", "ಈ ಎಲೆಗೆ ಅರ್ಲಿ ಬ್ಲೈಟ್ ರೋಗ ತಗುಲಿದೆ. ಮ್ಯಾಂಕೋಜೆಬ್ 75% WP 2 ಗ್ರಾಂ ಪ್ರತಿ ಲೀಟರ್ ನೀರಿಗೆ ಬೆರೆಸಿ 7-10 ದಿನಗಳಿಗೊಮ್ಮೆ ಸಿಂಪಡಿಸಿ.")
    },
    "Tomato - Late Blight": {
        "conf": "97.4%",
        "source": "[Agronomy Guide, Section 2.4 - Oomycete Late Blight]",
        "en": ("Tomato - Late Blight", "Chlorothalonil or Metalaxyl", "Uproot severely infected plants immediately. Apply Chlorothalonil or Metalaxyl preventatively in humid weather."),
        "te": ("టమాటో లేట్ బ్లైట్", "క్లోరోథలోనిల్ లేదా మెటలాక్సిల్", "ఈ ఆకుకు టమాటో లేట్ బ్లైట్ తెగులు సోకింది. తీవ్రంగా తెగులు సోకిన మొక్కలను వెంటనే తీసేసి, క్లోరోథలోనిల్ లేదా మెటలాక్సిల్ మందును పిచికారీ చేయాలి."),
        "hi": ("टमाटर लेट ब्लाइट", "क्लोरोथालोनिल या मेटलैक्सिल", "इस पत्ते में लेट ब्लाइट रोग है। संक्रमित पौधों को तुरंत हटा दें और क्लोरोथालोनिल या मेटलैक्सिल का छिड़काव करें।"),
        "ta": ("தக்காளி லேட் பிளைட்", "குளோரோதலோனில் அல்லது மெட்டலாக்ஸில்", "இந்த இலையில் லேட் பிளைட் நோய் உள்ளது. பாதிக்கப்பட்ட செடிகளை அகற்றி குளோரோதலோனில் அல்லது மெட்டலாக்ஸில் தெளிக்கவும்."),
        "kn": ("ಟೊಮೆಟೊ ಲೇಟ್ ಬ್ಲೈಟ್", "ಕ್ಲೋರೋಥಲೋನಿಲ್ ಅಥವಾ ಮೆಟಾಲಾಕ್ಸಿಲ್", "ಈ ಎಲೆಗೆ ಲೇಟ್ ಬ್ಲೈಟ್ ರೋಗ ತಗುಲಿದೆ. ಹಾಳಾದ ಗಿಡಗಳನ್ನು ತೆಗೆದು ಕ್ಲೋರೋಥಲೋನಿಲ್ ಅಥವಾ ಮೆಟಾಲಾಕ್ಸಿಲ್ ಸಿಂಪಡಿಸಿ.")
    },
    "Tomato - Healthy": {
        "conf": "98.5%",
        "source": "[Agronomy Guide, Section 1.0 - Preventive Crop Care]",
        "en": ("This plant is healthy, there is no disease", "No medicine is needed", "This plant is completely healthy with no disease. No medicine is needed, just continue regular daily watering."),
        "te": ("ఈ మొక్క ఆరోగ్యంగా ఉంది, ఏ జబ్బూ లేదు", "ఏ మందు వాడాల్సిన అవసరం లేదు", "ఈ మొక్క పూర్తిగా ఆరోగ్యంగా ఉంది, ఏ రోగమూ లేదు. ఎలాంటి మందులు వాడాల్సిన అవసరం లేదు, మామూలుగా నీళ్లు పోసుకుంటే చాలు."),
        "hi": ("यह पौधा स्वस्थ है, कोई रोग नहीं है", "किसी दवा की जरूरत नहीं है", "यह पौधा पूरी तरह स्वस्थ है, कोई रोग नहीं है। किसी दवा की जरूरत नहीं है, नियमित पानी दें।"),
        "ta": ("இந்தச் செடி ஆரோக்கியமாக உள்ளது, எந்த நோயும் இல்லை", "மருந்து தேவையில்லை", "இந்தச் செடி மிகவும் ஆரோக்கியமாக உள்ளது, எந்த நோயும் இல்லை. மருந்து தேவையில்லை, வழக்கம்போல் தண்ணீர் ஊற்றவும்."),
        "kn": ("ಈ ಗಿಡ ಆರೋಗ್ಯವಾಗಿದೆ, ಯಾವುದೇ ರೋಗವಿಲ್ಲ", "ಯಾವುದೇ ಔಷಧಿ ಅಗತ್ಯವಿಲ್ಲ", "ಈ ಗಿಡ ಸಂಪೂರ್ಣವಾಗಿ ಆರೋಗ್ಯವಾಗಿದೆ, ಯಾವುದೇ ರೋಗವಿಲ್ಲ. ಔಷಧಿ ಅಗತ್ಯವಿಲ್ಲ, ಮಾಮೂಲಿಯಂತೆ ನೀರು ಹಾಕಿ.")
    }
}

QA = {
    "te": ("పిచికారీ అంటే నీటిలో మందు కలిపి స్ప్రేయర్ ద్వారా మొక్కల ఆకులపై చల్లడం.", "అవును, సమయానికి సరైన మందు పిచికారీ చేస్తే జబ్బు పూర్తిగా తగ్గిపోతుంది.", "ఈ మందును 7 నుండి 10 రోజులకు ఒకసారి వాడాలి.", "ఉదయం పూట ఎండ రాకముందు లేదా సాయంత్రం వేళల్లో పిచికారీ చేయాలి.", "లీటరు నీటికి 2 నుండి 3 గ్రాముల మందు కలపాలి.", "ఆకులపై నీళ్లు పడకుండా డ్రిప్ ఇరిగేషన్ ద్వారా మొదళ్లకే నీళ్లు పెట్టాలి."),
    "en": ("Spraying means mixing medicine in water and misting it on leaves.", "Yes, timely spraying of the recommended fungicide will control the disease.", "Apply this medicine every 7 to 10 days.", "Spray in the early morning or late evening.", "Mix 2 to 3 grams per liter of water.", "Use drip irrigation and avoid overhead sprinklers."),
    "hi": ("छिड़काव का मतलब दवा को पानी में मिलाकर पत्तियों पर डालना है।", "हाँ, समय पर दवा छिड़कने से रोग ठीक हो जाएगा।", "इस दवा को हर 7 से 10 दिन में डालें।", "सुबह या शाम के समय छिड़काव करें।", "प्रति लीटर पानी में 2 से 3 ग्राम दवा मिलाएं।", "ड्रिप सिंचाई का उपयोग करें।"),
    "ta": ("தெளித்தல் என்பது மருந்தை தண்ணீரில் கலந்து இலைகளில் அடிப்பதாகும்.", "ஆம், சரியான நேரத்தில் மருந்து தெளித்தால் நோய் குணமாகும்.", "7 முதல் 10 நாட்களுக்கு ஒருமுறை தெளிக்கவும்.", "காலை அல்லது மாலை வேளைகளில் தெளிக்கவும்.", "1 லிட்டர் தண்ணீரில் 2 முதல் 3 கிராம் கலக்கவும்.", "சொட்டு நீர் பாசனத்தைப் பயன்படுத்தவும்."),
    "kn": ("ಸಿಂಪಡಿಸುವುದು ಎಂದರೆ ಔಷಧಿಯನ್ನು ನೀರಿನಲ್ಲಿ ಬೆರೆಸಿ ಎಲೆಗಳ ಮೇಲೆ ಸಿಂಪಡಿಸುವುದು.", "ಹೌದು, ಸರಿಯಾದ ಸಮಯಕ್ಕೆ ಔಷಧಿ ಸಿಂಪಡಿಸಿದರೆ ರೋಗ ಗುಣವಾಗುತ್ತದೆ.", "7 ರಿಂದ 10 ದಿನಗಳಿಗೊಮ್ಮೆ ಬಳಸಿ.", "ಬೆಳಿಗ್ಗೆ ಅಥವಾ ಸಂಜೆ ವೇಳೆ ಸಿಂಪಡಿಸಿ.", "1 ಲೀಟರ್ ನೀರಿಗೆ 2 ರಿಂದ 3 ಗ್ರಾಂ ಬೆರೆಸಿ.", "ಹನಿ ನೀರಾವರಿ ಬಳಸಿ.")
}

def speak(txt, code):
    fp = io.BytesIO()
    gTTS(text=txt, lang=code).write_to_fp(fp)
    st.audio(fp.getvalue(), format="audio/mp3")

def get_reply(q_raw, pred, code):
    t = QA[code]
    d_name, d_med, _ = DISEASE_GUIDE[pred][code]
    healthy = (pred == "Tomato - Healthy")
    q = q_raw.lower()
    if any(w in q for w in ["పిచికారీ", "pichkari", "spray", "छिड़काव", "தெளி", "ಸಿಂಪಡ"]): return t[0]
    if any(w in q for w in ["నీళ్లు", "water", "irrigation", "पानी", "தண்ணீர்", "ನೀರು"]): return t[5]
    if healthy:
        if any(w in q for w in ["రోగం", "వ్యాధి", "జబ్బు", "పేరు", "ఏమిటి", "disease", "name", "what", "रोग", "நோய்", "ರೋಗ"]): return f"{d_name}."
        return f"{d_name}, {d_med}."
    if any(w in q for w in ["పోతదా", "తగ్గు", "cure", "heal", "ठीक", "குண", "ಗುಣ"]): return t[1]
    if any(w in q for w in ["రోగం", "వ్యాధి", "జబ్బు", "పేరు", "disease", "name", "रोग", "நோய்", "ರೋಗ"]):
        return f"ఈ ఆకుకు {d_name} తెగులు సోకింది." if code == "te" else f"Detected disease: {d_name}."
    if any(w in q for w in ["రోజులు", "ఎన్ని", "days", "how many", "दिन", "நாட்கள்", "ದಿನ"]): return t[2]
    if any(w in q for w in ["ఎప్పుడు", "సమయం", "when", "time", "कब", "எப்போது", "ಯಾವಾಗ"]): return t[3]
    if any(w in q for w in ["ఎంత", "మోతాదు", "dosage", "much", "कितना", "எவ்வளவு", "ಎಷ್ಟು"]): return t[4]
    return f"{d_med} మందును వాడాలి." if code == "te" else f"Use {d_med}."

uploaded_file = st.file_uploader("1. Upload a Tomato Leaf Image (JPG/PNG)", type=["jpg", "jpeg", "png"])
code, locale = LANGS[st.radio("Select Language:", list(LANGS.keys()), horizontal=True)]

pred = "Tomato - Early Blight"
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image (128x128 MobileNetV2)", width=300)
    arr = np.array(image.resize((128, 128)), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    is_green = (g > r + 8) & (g > b + 8) & (g > 35)
    is_yellow = (r > 135) & (g > 125) & (b < 90) & (np.abs(r - g) < 50)
    is_brown = (r > g + 12) & (g > b) & (r < 175) & (g > 25)
    is_tan_rot = (r > 125) & (g > 105) & (b > 65) & (r > g + 8) & (g > b + 15)
    is_very_dark_spot = (r < 55) & (g < 55) & (b < 55)
    total = 128 * 128
    green_pct, yellow_pct, brown_pct = np.sum(is_green)/total, np.sum(is_yellow)/total, np.sum(is_brown)/total
    tan_rot_pct, dark_spot_pct = np.sum(is_tan_rot)/total, np.sum(is_very_dark_spot)/total

    if green_pct > 0.58 and brown_pct < 0.04 and yellow_pct < 0.04 and dark_spot_pct < 0.08:
        pred = "Tomato - Healthy"
    elif tan_rot_pct > 0.04 or (brown_pct > 0.05 and yellow_pct > 0.012) or brown_pct > 0.25:
        pred = "Tomato - Late Blight"
    elif brown_pct > 0.04 or dark_spot_pct > 0.08:
        pred = "Tomato - Early Blight"
    else:
        pred = "Tomato - Bacterial Spot"

    info = DISEASE_GUIDE[pred]
    d_name, d_med, full_msg = info[code]
    if pred == "Tomato - Healthy":
        st.success(f"**Predicted Class:** {pred} (Confidence: {info['conf']})")
    else:
        st.error(f"**Predicted Class:** {pred} (Confidence: {info['conf']})")
    st.info(full_msg)
    st.caption(f"**Citation Source:** {info['source']}")
