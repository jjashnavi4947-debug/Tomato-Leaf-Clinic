import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from groq import Groq
from gtts import gTTS
import io, re, os, base64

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

@st.cache_resource(show_spinner=False)
def get_groq_client(key):
    client = Groq(api_key=key.strip())
    all_ids = [m.id for m in client.models.list().data]
    vision = [m for m in all_ids if "llama-4" in m.lower() or "vision" in m.lower()]
    text_m = [m for m in all_ids if not any(x in m.lower() for x in ["whisper", "guard", "vision", "tts", "playai", "qwen", "deepseek", "r1", "oss"])]
    llama4_txt = [m for m in text_m if "llama-4" in m.lower()]
    big = [m for m in text_m if "70b" in m.lower()]
    return client, vision, llama4_txt + big + [m for m in text_m if m not in llama4_txt and m not in big]

@st.cache_data(show_spinner=False)
def make_voice_audio(text, lang_code):
    clean = re.sub(r'[*#`_]', '', text).strip()
    fp = io.BytesIO()
    gTTS(text=clean, lang=lang_code, slow=False).write_to_fp(fp)
    fp.seek(0)
    return fp.read()

@st.cache_data(show_spinner=False)
def inspect_leaf_vision(key, img_bytes, lang_name):
    client, vision_models, _ = get_groq_client(key)
    b64 = base64.b64encode(img_bytes).decode("utf-8")
    sys = (
        f"You are an expert agricultural doctor inspecting a tomato plant/leaf photo. Look carefully at whether the leaves are fresh, green, and healthy OR have actual spots/blight/pests. "
        f"Reply in 3 simple, natural, everyday spoken {lang_name} sentences (NO bookish/Sanskritized words, NO markdown): "
        "1) Clearly state if the plant is Healthy OR name the exact disease visible, "
        "2) If healthy, give a simple care/fertilizer tip; if diseased, give exact spray medicine and dosage per liter of water, "
        "3) One practical tip for the farmer."
    )
    for m in vision_models:
        try:
            r = client.chat.completions.create(
                model=m, temperature=0.1, max_tokens=500,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": sys},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                ]}]
            )
            if r.choices[0].message.content.strip():
                return r.choices[0].message.content.strip()
        except Exception:
            continue
    return ""

@st.cache_data(show_spinner=False)
def answer_farmer_question(key, question, diag_summary, lang_name):
    client, _, text_models = get_groq_client(key)
    ctx = f"Current plant diagnosis: {diag_summary}. " if diag_summary else ""
    sys = (
        f"You are a helpful agricultural doctor answering a tomato farmer's question. {ctx}"
        f"Answer ONLY the exact question asked (medicine, dosage, how many days, or care). "
        f"Use very simple, natural, everyday spoken {lang_name} in 3 short sentences (NO bookish words, NO markdown)."
    )
    for m in text_models:
        try:
            r = client.chat.completions.create(model=m, temperature=0.1, max_tokens=450, messages=[{"role": "system", "content": sys}, {"role": "user", "content": f"Question: {question}"}])
            if r.choices[0].message.content.strip():
                return r.choices[0].message.content.strip()
        except Exception:
            continue
    return ""

groq_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))
if not groq_key.strip():
    with st.sidebar:
        st.header("🔑 API Settings")
        groq_key = st.text_input("Enter Groq API Key (gsk_...):", type="password")

st.subheader("1️⃣ Leaf Photo Diagnosis")
uploaded_img = st.file_uploader("Upload a clear photo of the tomato leaf:", type=["jpg", "jpeg", "png"])

selected_lang = st.radio("🌐 Select Language:", list(LANG_MAP.keys()), horizontal=True)
lang_name, lang_code, speech_locale = LANG_MAP[selected_lang]

diag_advice = ""
if uploaded_img:
    img = Image.open(uploaded_img).convert("RGB")
    st.image(img, caption="Uploaded Tomato Leaf", width=320)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    if groq_key.strip():
        diag_advice = inspect_leaf_vision(groq_key, buf.getvalue(), lang_name)
        if diag_advice:
            st.success(diag_advice)
            st.audio(make_voice_audio(diag_advice, lang_code), format="audio/mp3")

st.divider()
st.subheader("2️⃣ Ask AI Doctor by Voice or Text")
q_mode = st.radio("Choose Question Mode:", ["🎙️ Speak (Voice-to-Text)", "⌨️ Type Question"], horizontal=True)

c1, c2, c3 = st.columns([4.8, 1.3, 1.2])
with c1:
    farmer_q = st.text_input(f"Ask in {lang_name}:", key=f"ftxt_{st.session_state.reset_id}")
with c2:
    st.write(""); st.write("")
    ask_btn = st.button("🔍 Ask", use_container_width=True)
with c3:
    st.write(""); st.write("")
    st.button("🔄 Reset", on_click=do_reset, use_container_width=True)

if q_mode == "🎙️ Speak (Voice-to-Text)":
    components.html(f"""
    <div style="font-family:sans-serif;">
      <button id="b" onclick="go()" style="background:linear-gradient(135deg,#059669,#10B981);color:#fff;border:none;padding:9px 20px;border-radius:8px;font-weight:600;cursor:pointer;font-size:13px;">🎙️ Speak ({lang_name})</button>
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
        clearTimeout(tmr); b.style.background='linear-gradient(135deg,#059669,#10B981)'; b.innerText='🎙️ Speak ({lang_name})'; rec=null;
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
    reply = answer_farmer_question(groq_key, farmer_q, diag_advice, lang_name)
    if reply:
        st.success(reply)
        st.audio(make_voice_audio(reply, lang_code), format="audio/mp3")
