import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from transformers import pipeline
from groq import Groq
from gtts import gTTS
from deep_translator import GoogleTranslator
import io, re, os

st.set_page_config(page_title="Tomato Leaf Clinic (Multilingual AI)", page_icon="🍅", layout="centered")
st.title("🍅 Tomato Leaf Clinic — Multilingual AI Doctor")
st.write("Upload a tomato leaf photo, select your language, and listen or ask questions by voice/text.")

if "reset_id" not in st.session_state:
    st.session_state.reset_id = 0

def do_reset():
    st.session_state.reset_id += 1

LANG_MAP = {
    "English": ("en", "en-IN"),
    "తెలుగు (Telugu)": ("te", "te-IN"),
    "हिन्दी (Hindi)": ("hi", "hi-IN"),
    "தமிழ் (Tamil)": ("ta", "ta-IN"),
    "ಕನ್ನಡ (Kannada)": ("kn", "kn-IN"),
}

@st.cache_resource(show_spinner="Loading Tomato Leaf Disease Model...")
def load_leaf_model():
    return pipeline("image-classification", model="wellCh4n/tomato-leaf-disease-classification-resnet50")

@st.cache_resource(show_spinner=False)
def get_groq_client(key):
    client = Groq(api_key=key.strip())
    ids = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in ["whisper", "guard", "vision", "tts", "playai", "qwen", "deepseek", "r1", "oss"])]
    big = [m for m in ids if "70b" in m.lower() or "versatile" in m.lower()]
    return client, big + [m for m in ids if m not in big]

@st.cache_data(show_spinner=False)
def make_voice_audio(text, lang_code):
    clean = re.sub(r'[*#`_]', '', text).strip()
    fp = io.BytesIO()
    gTTS(text=clean, lang=lang_code, slow=False).write_to_fp(fp)
    fp.seek(0)
    return fp.read()

@st.cache_data(show_spinner=False)
def get_clean_answer(key, prompt_en, lang_code):
    client, models = get_groq_client(key)
    sys = (
        "You are an expert agricultural doctor helping a tomato farmer. Answer clearly and directly in 3 short, simple English sentences. "
        "Include exact medicine/spray name, dosage per liter of water, and how many days/times to use it. No markdown or bullet numbers."
    )
    en_reply = ""
    for m in models:
        try:
            r = client.chat.completions.create(model=m, temperature=0.1, max_tokens=400, messages=[{"role": "system", "content": sys}, {"role": "user", "content": prompt_en}])
            if r.choices[0].message.content.strip():
                en_reply = r.choices[0].message.content.strip()
                break
        except Exception:
            continue
    if not en_reply or lang_code == "en":
        return en_reply
    return GoogleTranslator(source="en", target=lang_code).translate(en_reply)

groq_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))
if not groq_key.strip():
    with st.sidebar:
        st.header("🔑 API Settings")
        groq_key = st.text_input("Enter Groq API Key (gsk_...):", type="password")

st.subheader("1️⃣ Leaf Photo Diagnosis")
uploaded_img = st.file_uploader("Upload a clear photo of the tomato leaf:", type=["jpg", "jpeg", "png"])

selected_lang = st.radio("🌐 Select Language:", list(LANG_MAP.keys()), horizontal=True)
lang_code, speech_locale = LANG_MAP[selected_lang]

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

    if groq_key.strip():
        diag_advice = get_clean_answer(groq_key, f"Tomato leaf diagnosed with {detected_disease}. Explain what disease this is, exact medicine and dosage per liter of water, and how many days to spray.", lang_code)
        if diag_advice:
            st.info(diag_advice)
            st.audio(make_voice_audio(diag_advice, lang_code), format="audio/mp3")

st.divider()
st.subheader("2️⃣ Ask AI Doctor by Voice or Text")
q_mode = st.radio("Choose Question Mode:", ["🎙️ Speak (Voice-to-Text)", "⌨️ Type Question"], horizontal=True)

c1, c2, c3 = st.columns([4.8, 1.3, 1.2])
with c1:
    farmer_q = st.text_input(f"Ask in {selected_lang}:", key=f"ftxt_{st.session_state.reset_id}")
with c2:
    st.write(""); st.write("")
    ask_btn = st.button("🔍 Ask", use_container_width=True)
with c3:
    st.write(""); st.write("")
    st.button("🔄 Reset", on_click=do_reset, use_container_width=True)

if q_mode == "🎙️ Speak (Voice-to-Text)":
    components.html(f"""
    <div style="font-family:sans-serif;">
      <button id="b" onclick="go()" style="background:linear-gradient(135deg,#059669,#10B981);color:#fff;border:none;padding:9px 20px;border-radius:8px;font-weight:600;cursor:pointer;font-size:13px;">🎙️ Speak ({selected_lang})</button>
      <div id="s" style="margin-top:8px;font-size:14px;color:#1E293B;font-weight:500;">Click Speak → wait for GREEN 'SPEAK NOW' → talk</div>
    </div>
    <script>
    let rec=null, tmr=null, finalized='', inter='';
    function fillReact(box, val){{
      const lastVal = box.value; box.value = val;
      const event = new Event('input', {{ bubbles: true }});
      if (box._valueTracker) box._valueTracker.setValue(lastVal);
      box.dispatchEvent(event);
    }}
    function go(){{
      const b=document.getElementById('b'), s=document.getElementById('s');
      if(rec){{ try{{rec.stop();}}catch(e){{}} return; }}
      const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
      if(!SR){{s.innerText='Use Chrome/Edge';return;}}
      finalized=''; inter='';
      rec=new SR(); rec.lang='{speech_locale}'; rec.continuous=true; rec.interimResults=true;
      b.style.background='#F59E0B'; b.innerText='⏳ Opening Mic...'; s.innerText='Wait 1 second...';
      rec.onaudiostart=()=>{{
        b.style.background='#DC2626'; b.innerText='🟢 SPEAK NOW'; s.innerText='🎙️ Mic is OPEN! Speak now...';
      }};
      rec.onresult=(e)=>{{
        inter='';
        for(let i=e.resultIndex;i<e.results.length;i++){{
          const t=e.results[i][0].transcript;
          if(e.results[i].isFinal) finalized += ' ' + t.trim();
          else inter += t;
        }}
        const live=(finalized+' '+inter).trim();
        s.innerText='🗣️ '+live;
        const box=[...window.parent.document.querySelectorAll('input[type="text"]')].pop();
        if(box) fillReact(box, live);
        clearTimeout(tmr); tmr=setTimeout(()=>{{ try{{rec.stop();}}catch(err){{}} }}, 2500);
      }};
      rec.onend=()=>{{
        clearTimeout(tmr); b.style.background='linear-gradient(135deg,#059669,#10B981)'; b.innerText='🎙️ Speak ({selected_lang})'; rec=null;
        const txt=(finalized+' '+inter).trim();
        if(txt){{
          s.innerText='✅ '+txt;
          const box=[...window.parent.document.querySelectorAll('input[type="text"]')].pop();
          if(box){{
            box.focus(); fillReact(box, txt);
            const btn=[...window.parent.document.querySelectorAll('button')].find(x=>x.innerText.includes('Ask'));
            setTimeout(()=>{{if(btn)btn.click();}},200);
          }}
        }}
      }};
      rec.start();
    }}
    </script>""", height=72)

if (ask_btn or farmer_q.strip()) and farmer_q.strip() and groq_key.strip():
    q_en = GoogleTranslator(source="auto", target="en").translate(farmer_q) if lang_code != "en" else farmer_q
    ctx = f"Detected leaf disease: {detected_disease}. " if detected_disease else "Topic: Tomato leaf disease treatment. "
    reply = get_clean_answer(groq_key, f"{ctx}Farmer asks: {q_en}. Answer this exact question directly.", lang_code)
    if reply:
        st.success(reply)
        st.audio(make_voice_audio(reply, lang_code), format="audio/mp3")
