import streamlit as st
from PIL import Image
from transformers import pipeline
from groq import Groq
from gtts import gTTS
import speech_recognition as sr
import io, re, os, requests

st.set_page_config(page_title="Tomato Leaf Clinic (Multilingual AI)", page_icon="🍅", layout="centered")
st.title("🍅 Tomato Leaf Clinic — Multilingual AI Doctor")
st.write("Upload a tomato leaf photo, select your language, and listen or ask questions by voice/text.")

if "reset_id" not in st.session_state:
    st.session_state.reset_id = 0

def do_reset():
    st.session_state.reset_id += 1

LANG_MAP = {
    "English": ("English", "en", "en-IN"),
    "తెలుగు (Telugu)": ("Telugu", "te", "te-IN"),
    "हिन्दी (Hindi)": ("Hindi", "hi", "hi-IN"),
    "தமிழ் (Tamil)": ("Tamil", "ta", "ta-IN"),
    "ಕನ್ನಡ (Kannada)": ("Kannada", "kn", "kn-IN"),
}

DISEASE_KB_TE = {
    "healthy": {
        "name": "ఈ మొక్క పూర్తిగా ఆరోగ్యంగా ఉంది, ఏ రోగమూ లేదు.",
        "med": "ఈ మొక్క ఆరోగ్యంగా ఉంది, ఎలాంటి మందు వాడాల్సిన అవసరం లేదు.",
        "days": "మందు అవసరం లేదు, మామూలుగా రోజూ నీళ్లు పోసుకుంటే చాలు.",
        "care": "మొక్కలకు తగినంత ఎండ తగిలేలా చూస్తూ, మొదళ్లలో నీరు నిలవకుండా జాగ్రత్త పడండి."
    },
    "bacterial spot": {
        "name": "ఈ ఆకుకు బాక్టీరియా మచ్చ తెగులు (Bacterial Spot) ఉంది.",
        "med": "కాపర్ ఆక్సీక్లోరైడ్ (Copper Oxychloride) మందును లీటరు నీటికి 3 గ్రాములు కలిపి పిచికారీ చేయాలి.",
        "days": "ఈ మందును 7 రోజులకు ఒకసారి చొప్పున 2 నుండి 3 సార్లు ఉదయం లేదా సాయంత్రం పిచికారీ చేయాలి.",
        "care": "మచ్చలు ఉన్న కింది ఆకులను తీసేసి, ఆకులపై నీళ్లు పడకుండా మొదళ్లకే నీరు పెట్టండి."
    },
    "early blight": {
        "name": "ఈ ఆకుకు ముందస్తు ఆకు మాడు తెగులు (Early Blight) ఉంది.",
        "med": "మంకోజెబ్ (Mancozeb) మందును లీటరు నీటికి 2.5 గ్రాములు కలిపి ఆకులపై పిచికారీ చేయాలి.",
        "days": "ఈ మందును 7 నుండి 10 రోజులకు ఒకసారి చొప్పున 2 లేదా 3 సార్లు వాడాలి.",
        "care": "తెగులు సోకిన పాత ఆకులను తుంచి దూరంగా పడేసి, మొక్కల మధ్య గాలి ఆడేలా చూడండి."
    },
    "late blight": {
        "name": "ఈ ఆకుకు ఆలస్యపు ఆకు మాడు తెగులు (Late Blight) ఉంది.",
        "med": "రిడోమిల్ గోల్డ్ (Ridomil Gold) మందును లీటరు నీటికి 2 గ్రాములు కలిపి పిచికారీ చేయాలి.",
        "days": "ఈ మందును 7 రోజులకు ఒకసారి చొప్పున 2 నుండి 3 సార్లు పిచికారీ చేయాలి.",
        "care": "పొలంలో నీరు నిలవకుండా చూసి, వర్షం లేదా మంచు ఎక్కువగా ఉన్నప్పుడు సాయంత్రం నీళ్లు పెట్టకండి."
    },
    "leaf mold": {
        "name": "ఈ ఆకుకు ఆకు బూజు తెగులు (Leaf Mold) ఉంది.",
        "med": "క్లోరోథలోనిల్ (Chlorothalonil) లేదా మంకోజెబ్ మందును లీటరు నీటికి 2 గ్రాములు కలిపి పిచికారీ చేయాలి.",
        "days": "ఈ మందును 7 రోజులకు ఒకసారి చొప్పున 2 సార్లు ఆకుల అడుగు భాగంలో పిచికారీ చేయాలి.",
        "care": "మొక్కలకు గాలి, వెలుతురు బాగా తగిలేలా కొమ్మలను కొద్దిగా కత్తిరించండి."
    },
    "septoria leaf spot": {
        "name": "ఈ ఆకుకు సెప్టోరియా ఆకు మచ్చ తెగులు (Septoria Leaf Spot) ఉంది.",
        "med": "మంకోజెబ్ (Mancozeb) లేదా కార్బెండజిమ్ మందును లీటరు నీటికి 2 గ్రాములు కలిపి పిచికారీ చేయాలి.",
        "days": "ఈ మందును 7 రోజులకు ఒకసారి చొప్పున 2 నుండి 3 సార్లు పిచికారీ చేయాలి.",
        "care": "మచ్చలు ఉన్న కింది ఆకులను తీసేసి, మొక్కల మొదళ్లలో నీరు నిలవకుండా చూడండి."
    },
    "spider mites": {
        "name": "ఈ ఆకుకు ఎర్ర నల్లి పురుగు (Spider Mites) సోకింది.",
        "med": "వేప నూనె (Neem Oil) 5 మిల్లీలీటర్లు లేదా అబామెక్టిన్ మందును లీటరు నీటికి కలిపి పిచికారీ చేయాలి.",
        "days": "ఈ మందును 5 నుండి 7 రోజులకు ఒకసారి చొప్పున 2 సార్లు ఆకుల అడుగు భాగంలో పిచికారీ చేయాలి.",
        "care": "మొక్కలపై దుమ్ము లేకుండా నీటితో కడిగి, పొలం చుట్టూ కలుపు మొక్కలను తీసేయండి."
    },
    "target spot": {
        "name": "ఈ ఆకుకు టార్గెట్ మచ్చ తెగులు (Target Spot) ఉంది.",
        "med": "అజోక్సిస్ట్రోబిన్ (Azoxystrobin) మందును లీటరు నీటికి 1 మిల్లీలీటరు కలిపి పిచికారీ చేయాలి.",
        "days": "ఈ మందును 7 నుండి 10 రోజులకు ఒకసారి చొప్పున 2 సార్లు వాడాలి.",
        "care": "తెగులు సోకిన కింది ఆకులను తొలగించి, మొక్కల మధ్య గాలి బాగా ఆడేలా చూడండి."
    },
    "yellow leaf curl": {
        "name": "ఈ ఆకుకు ఆకు ముడత వైరస్ తెగులు (Yellow Leaf Curl Virus) ఉంది.",
        "med": "తెల్లదోమ నివారణకు ఇమిడాక్లోప్రిడ్ (Imidacloprid) మందును లీటరు నీటికి 0.5 మిల్లీలీటర్లు కలిపి పిచికారీ చేయాలి.",
        "days": "ఈ మందును 10 రోజులకు ఒకసారి చొప్పున 2 సార్లు పిచికారీ చేయాలి.",
        "care": "బాగా ముడుచుకుపోయిన మొక్కలను పీకేసి, పొలంలో పసుపు రంగు జిగురు అట్టలు పెట్టండి."
    },
    "mosaic virus": {
        "name": "ఈ ఆకుకు మొజాయిక్ వైరస్ తెగులు (Mosaic Virus) ఉంది.",
        "med": "వైరస్ వ్యాప్తిని ఆపడానికి వేప నూనె 5 మిల్లీలీటర్లు లీటరు నీటికి కలిపి పిచికారీ చేయాలి.",
        "days": "ఈ మందును 7 రోజులకు ఒకసారి చొప్పున 2 సార్లు పిచికారీ చేయాలి.",
        "care": "తెగులు సోకిన మొక్కలను వెంటనే తీసేసి, చేతులు శుభ్రంగా కడుక్కున్నాకే ఇతర మొక్కలను తాకండి."
    }
}

def get_telugu_kb_reply(disease_en, question=""):
    low_d = disease_en.lower()
    entry = DISEASE_KB_TE["septoria leaf spot"]
    for k, v in DISEASE_KB_TE.items():
        if k in low_d:
            entry = v
            break
    if not question:
        return f"{entry['name']} {entry['med']}"
    q = question.lower()
    if any(w in q for w in ["రోజులు", "ఎప్పుడు", "ఎన్ని సార్లు", "days", "when"]):
        return entry["days"]
    if any(w in q for w in ["మందు", "ఏం కొట్టాలి", "స్ప్రే", "medicine", "spray"]):
        return entry["med"]
    if any(w in q for w in ["జాగ్రత్త", "ఎలా", "care", "prevent"]):
        return entry["care"]
    if any(w in q for w in ["రోగం", "ఏమిటి", "వ్యాధి", "జబ్బు", "ఎలా ఉంది", "disease"]):
        return entry["name"]
    return f"{entry['med']} {entry['days']}"

@st.cache_resource(show_spinner="Loading Tomato Leaf Disease Model...")
def load_leaf_model():
    return pipeline("image-classification", model="wellCh4n/tomato-leaf-disease-classification-resnet50")

@st.cache_resource(show_spinner=False)
def get_groq_client(key):
    client = Groq(api_key=key.strip())
    ids = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in ["whisper", "guard", "vision", "tts", "playai", "qwen", "deepseek", "r1", "oss"])]
    fast = [m for m in ids if "8b" in m.lower() or "instant" in m.lower()]
    return client, fast + [m for m in ids if m not in fast]

@st.cache_data(show_spinner=False)
def google_stt_from_wav(wav_bytes, locale):
    r = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(wav_bytes)) as src:
        audio_data = r.record(src)
    try:
        return r.recognize_google(audio_data, language=locale)
    except Exception:
        return ""

@st.cache_data(show_spinner=False)
def make_voice_audio(text, lang_code):
    clean = re.sub(r'[*#`_]', '', text).strip()
    fp = io.BytesIO()
    gTTS(text=clean, lang=lang_code, slow=False).write_to_fp(fp)
    fp.seek(0)
    return fp.read()

@st.cache_data(show_spinner=False)
def translate_gtx(text_en, target_code):
    if target_code == "en" or not text_en:
        return text_en
    try:
        r = requests.get("https://googleapis.com", params={"client": "gtx", "sl": "en", "tl": target_code, "dt": "t", "q": text_en}, timeout=5)
        return "".join(part[0] for part in r.json()[0] if part[0])
    except Exception:
        return text_en

@st.cache_data(show_spinner=False)
def get_other_lang_answer(key, prompt_en, lang_code):
    client, models = get_groq_client(key)
    sys = "Reply in ONE crisp, simple English sentence (max 18 words) answering the tomato farming question directly with medicine/dosage/days."
    en_ans = ""
    for m in models:
        try:
            r = client.chat.completions.create(model=m, temperature=0.1, max_tokens=100, messages=[{"role": "system", "content": sys}, {"role": "user", "content": prompt_en}])
            if r.choices[0].message.content.strip():
                en_ans = r.choices[0].message.content.strip()
                break
        except Exception:
            continue
    return translate_gtx(en_ans, lang_code)

groq_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))
if not groq_key.strip():
    with st.sidebar:
        st.header("🔑 API Settings")
        groq_key = st.text_input("Enter Groq API Key (gsk_...):", type="password")

st.subheader("1️⃣ Leaf Photo Diagnosis")
uploaded_img = st.file_uploader("Upload a clear photo of the tomato leaf:", type=["jpg", "jpeg", "png"])

selected_lang = st.radio("🌐 Select Language:", list(LANG_MAP.keys()), horizontal=True)
lang_name, lang_code, speech_locale = LANG_MAP[selected_lang]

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

    if lang_code == "te":
        diag_advice = get_telugu_kb_reply(detected_disease)
    elif groq_key.strip():
        diag_advice = get_other_lang_answer(groq_key, f"Tomato leaf has {detected_disease}. State disease and spray dosage.", lang_code)
    else:
        diag_advice = ""

    if diag_advice:
        st.info(diag_advice)
        st.audio(make_voice_audio(diag_advice, lang_code), format="audio/mp3")

st.divider()
st.subheader("2️⃣ Ask AI Doctor by Voice or Text")
q_mode = st.radio("Choose Question Mode:", ["🎙️ Speak (Voice-to-Text)", "⌨️ Type Question"], horizontal=True)

spoken_val = ""
if q_mode == "🎙️ Speak (Voice-to-Text)":
    audio = st.audio_input(f"Click mic → wait for 00:01 → speak in {lang_name} → click stop:", key=f"fmic_{st.session_state.reset_id}_{lang_code}")
    if audio:
        spoken_val = google_stt_from_wav(audio.getvalue(), speech_locale)

farmer_q = st.text_input(f"Your Question ({lang_name}):", value=spoken_val, key=f"ftxt_{st.session_state.reset_id}_{hash(spoken_val)}")
st.button("🔄 Reset", on_click=do_reset)

if farmer_q.strip():
    if lang_code == "te":
