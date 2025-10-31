import streamlit as st
import os
import sys
import json
from datetime import datetime
import re

try:
    from langchain_community.document_loaders import WikipediaLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_community.llms import Ollama
    from langchain.chains import RetrievalQA 
    from langchain.prompts import PromptTemplate
    from langchain_openai import ChatOpenAI
    from langchain_anthropic import ChatAnthropic
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError as e:
    st.error(f"Error: Library tidak ditemukan - {e}")
    st.info("Jalankan: pip install -r requirements.txt")
    sys.exit()

# Config
WIKI_TOPICS = [
    "Perdagangan rempah-rempah", "Jalur Rempah", 
    "Vereenigde Oostindische Compagnie", "Kepulauan Maluku", 
    "Kepulauan Banda", "Pala", "Cengkih", "Lada"
]
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH = "faiss_rempah_index"
HISTORY_FILE = "chat_history.json"

PROMPT_TPL = """Kamu asisten AI untuk sejarah rempah Nusantara. 
Jawab dalam Bahasa Indonesia yang jelas.

Konteks: {context}
Pertanyaan: {question}

Jawaban singkat dan informatif:"""

# Utils
def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return []
    return []

def save_history(hist):
    try:
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(hist, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.error(f"Gagal simpan history: {e}")

def add_history(user, bot, srcs=[]):
    if "chat_hist" not in st.session_state:
        st.session_state.chat_hist = load_history()
    
    entry = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "q": user,
        "a": bot,
        "src": srcs
    }
    st.session_state.chat_hist.append(entry)
    save_history(st.session_state.chat_hist)

def export_history():
    if "chat_hist" not in st.session_state or not st.session_state.chat_hist:
        return "Belum ada riwayat."
    
    txt = "="*50 + "\nRIWAYAT CHAT REMPAH BOT\n" + "="*50 + "\n\n"
    for i, e in enumerate(st.session_state.chat_hist, 1):
        txt += f"[{e['ts']}]\nQ: {e['q']}\nA: {e['a']}\n"
        if e.get('src'):
            txt += f"Sumber: {', '.join(e['src'])}\n"
        txt += "\n" + "-"*50 + "\n\n"
    return txt

def init_llm(typ, key=None, mdl=None):
    try:
        if typ == "Ollama (Local)":
            return Ollama(model=mdl or "llama3", temperature=0.7)
        elif typ == "OpenAI (GPT)":
            if not key: raise ValueError("API Key diperlukan")
            return ChatOpenAI(model=mdl or "gpt-3.5-turbo", temperature=0.7, api_key=key)
        elif typ == "Anthropic (Claude)":
            if not key: raise ValueError("API Key diperlukan")
            return ChatAnthropic(model=mdl or "claude-3-sonnet-20240229", temperature=0.7, api_key=key)
        elif typ == "Google (Gemini)":
            if not key: raise ValueError("API Key diperlukan")
            return ChatGoogleGenerativeAI(model=mdl or "gemini-pro", temperature=0.7, google_api_key=key)
        else:
            raise ValueError(f"LLM tidak dikenal: {typ}")
    except Exception as e:
        st.error(f"Error init {typ}: {e}")
        return None

def check_rempah(q):
    kws = ["rempah", "pala", "cengkih", "lada", "voc", "belanda", "maluku", "banda", 
           "perdagangan", "kolonial", "nusantara", "spice", "trade", "dutch"]
    q_clean = re.sub(r'[^\w\s]', ' ', q.lower())
    return any(k in q_clean for k in kws)

def get_wiki_link(ttl):
    return f"https://id.wikipedia.org/wiki/{ttl.replace(' ', '_')}" if ttl else None

@st.cache_resource
def setup_rag(_llm):
    with st.status("🚀 Memuat sistem...", expanded=True) as status:
        try:
            st.write("📚 Mengunduh artikel Wikipedia...")
            docs = WikipediaLoader(query=WIKI_TOPICS, load_max_docs=3, lang="id").load()
            st.write(f"✅ Berhasil memuat {len(docs)} artikel")
            
            st.write("✂️ Memproses teks...")
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500, chunk_overlap=50,
                separators=["\n\n", "\n", ".", "!", "?", " ", ""]
            )
            chunks = splitter.split_documents(docs)
            st.write(f"✅ Dibuat {len(chunks)} chunks")
            
            st.write("🧠 Membuat embedding & index...")
            embed = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
            
            if os.path.exists(INDEX_PATH):
                vstore = FAISS.load_local(INDEX_PATH, embed, allow_dangerous_deserialization=True)
                st.write("✅ Index berhasil dimuat")
            else:
                vstore = FAISS.from_documents(chunks, embed)
                vstore.save_local(INDEX_PATH)
                st.write("✅ Index baru berhasil dibuat")
            
            st.write("⚡ Menyiapkan RAG chain...")
            prompt = PromptTemplate(template=PROMPT_TPL, input_variables=["context", "question"])
            qa = RetrievalQA.from_chain_type(
                llm=_llm,
                chain_type="stuff",
                retriever=vstore.as_retriever(search_kwargs={"k": 3}),
                return_source_documents=True,
                chain_type_kwargs={"prompt": prompt}
            )
            
            status.update(label="🎉 Sistem siap digunakan!", state="complete")
            return qa, docs
        except Exception as e:
            status.update(label="❌ Setup gagal", state="error")
            st.error(f"Error: {e}")
            return None, None

# UI Setup
st.set_page_config(page_title="Rempah Bot", page_icon="🌶️", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    * {font-family: 'Poppins', sans-serif;}
    
    .main {background: linear-gradient(135deg, #fef9f3 0%, #fef3e8 100%);}
    
    .hdr {
        font-size: 3em; 
        font-weight: 700;
        color: #2c1810; 
        text-align: center; 
        padding: 25px;
        background: linear-gradient(135deg, #d4a574 0%, #c4915a 50%, #8b6f47 100%);
        border-radius: 20px;
        margin-bottom: 15px;
        box-shadow: 0 8px 32px rgba(140, 82, 45, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .hdr:before {
        content: "";
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(45deg, transparent, rgba(255,255,255,0.1), transparent);
        transform: rotate(45deg);
        animation: shine 3s infinite;
    }
    
    @keyframes shine {
        0% {transform: translateX(-100%) translateY(-100%) rotate(45deg);}
        100% {transform: translateX(100%) translateY(100%) rotate(45deg);}
    }
    
    .sub {
        text-align: center; 
        color: #6b4423; 
        font-size: 1.1em;
        font-weight: 300;
        margin-bottom: 30px;
        letter-spacing: 0.5px;
    }
    
    .umsg {
        background: linear-gradient(135deg, #4a90e2 0%, #357abd 100%);
        color: white;
        padding: 16px 22px;
        border-radius: 20px 20px 5px 20px;
        margin: 12px 0 12px 18%;
        box-shadow: 0 4px 15px rgba(74, 144, 226, 0.3);
        animation: slideInRight 0.4s ease-out;
        font-size: 0.95em;
        line-height: 1.6;
    }
    
    .amsg {
        background: linear-gradient(135deg, #ff7b54 0%, #ff6037 100%);
        color: white;
        padding: 16px 22px;
        border-radius: 20px 20px 20px 5px;
        margin: 12px 18% 12px 0;
        box-shadow: 0 4px 15px rgba(255, 123, 84, 0.3);
        animation: slideInLeft 0.4s ease-out;
        font-size: 0.95em;
        line-height: 1.6;
    }
    
    @keyframes slideInRight {
        from {opacity: 0; transform: translateX(30px);}
        to {opacity: 1; transform: translateX(0);}
    }
    
    @keyframes slideInLeft {
        from {opacity: 0; transform: translateX(-30px);}
        to {opacity: 1; transform: translateX(0);}
    }
    
    .src {
        background: linear-gradient(135deg, #fff9e6 0%, #fff4d6 100%);
        border-left: 4px solid #f4a261;
        padding: 12px 16px;
        margin-top: 10px;
        border-radius: 8px;
        font-size: 0.88em;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    
    .src a {
        color: #2a9d8f;
        text-decoration: none;
        font-weight: 500;
        margin-right: 12px;
        transition: all 0.3s ease;
    }
    
    .src a:hover {
        color: #21867a;
        text-decoration: underline;
        transform: translateX(2px);
    }
    
    .stat {
        background: linear-gradient(135deg, #264653 0%, #2a9d8f 100%);
        color: white;
        padding: 24px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 6px 20px rgba(42, 157, 143, 0.3);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .stat:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(42, 157, 143, 0.4);
    }
    
    .stat .num {
        font-size: 2.2em;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .stat .lbl {
        font-size: 0.9em;
        opacity: 0.95;
        font-weight: 300;
        letter-spacing: 0.5px;
        margin-top: 5px;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #e76f51 0%, #f4a261 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 500;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(231, 111, 81, 0.3);
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #f4a261 0%, #e76f51 100%);
        box-shadow: 0 6px 16px rgba(231, 111, 81, 0.4);
        transform: translateY(-2px);
    }
    
    .stTextInput>div>div>input {
        border-radius: 10px;
        border: 2px solid #e9c46a;
        padding: 12px;
        font-size: 0.95em;
    }
    
    .stTextInput>div>div>input:focus {
        border-color: #f4a261;
        box-shadow: 0 0 0 0.2rem rgba(244, 162, 97, 0.25);
    }
    
    .sidebar .stMarkdown {
        font-size: 0.9em;
    }
    
    .stExpander {
        border-radius: 10px;
        border: 1px solid #e9c46a;
        background: white;
    }
    
    div[data-testid="stChatInput"] {
        background: white;
        border-radius: 15px;
        border: 2px solid #e9c46a;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    div[data-testid="stChatInput"]:focus-within {
        border-color: #f4a261;
        box-shadow: 0 4px 16px rgba(244, 162, 97, 0.3);
    }
    
    .info-card {
        background: linear-gradient(135deg, #ffffff 0%, #fef9f3 100%);
        border-radius: 12px;
        padding: 15px;
        border-left: 4px solid #e76f51;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hdr">🌶️ Chatbot Rempah Nusantara 🌿</div>', unsafe_allow_html=True)
st.markdown('<p class="sub">✨ Jelajahi kekayaan sejarah perdagangan rempah Indonesia dengan AI ✨</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## ⚙️ Konfigurasi Model")
    
    llm_typ = st.selectbox("Pilih LLM:", 
        ["Ollama (Local)", "OpenAI (GPT)", "Anthropic (Claude)", "Google (Gemini)"],
        help="Pilih model yang ingin digunakan")
    
    api_key = None
    if llm_typ == "Ollama (Local)":
        st.markdown('<div class="info-card">💻 <b>Mode Lokal</b><br>Gratis & Private</div>', unsafe_allow_html=True)
        mdl = st.text_input("Model:", value="llama3", placeholder="llama3, llama2, dll")
    elif llm_typ == "OpenAI (GPT)":
        st.markdown('<div class="info-card">☁️ <b>OpenAI Cloud</b><br>Perlu API Key</div>', unsafe_allow_html=True)
        api_key = st.text_input("API Key:", type="password", placeholder="sk-...")
        mdl = st.selectbox("Model:", ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo"])
        if api_key:
            st.success("✓ API Key tersimpan")
    elif llm_typ == "Anthropic (Claude)":
        st.markdown('<div class="info-card">☁️ <b>Anthropic Cloud</b><br>Perlu API Key</div>', unsafe_allow_html=True)
        api_key = st.text_input("API Key:", type="password", placeholder="sk-ant-...")
        mdl = st.selectbox("Model:", ["claude-3-sonnet-20240229", "claude-3-opus-20240229"])
        if api_key:
            st.success("✓ API Key tersimpan")
    elif llm_typ == "Google (Gemini)":
        st.markdown('<div class="info-card">☁️ <b>Google Cloud</b><br>Perlu API Key</div>', unsafe_allow_html=True)
        api_key = st.text_input("API Key:", type="password", placeholder="AIza...")
        mdl = st.selectbox("Model:", ["gemini-pro", "gemini-1.5-pro"])
        if api_key:
            st.success("✓ API Key tersimpan")
    
    if st.button("🔄 Terapkan Konfigurasi", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()
    
    st.markdown("---")
    
    st.markdown("### 📖 Tentang Bot")
    st.markdown("""
    <div class="info-card">
    <b>RAG Technology</b><br>
    Bot ini menggunakan Retrieval-Augmented Generation untuk menjawab pertanyaan 
    berdasarkan data Wikipedia Indonesia.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 💡 Contoh Pertanyaan")
    examples = [
        ("🏛️", "Apa itu VOC?"),
        ("🌰", "Sejarah pala"),
        ("💰", "Kenapa rempah mahal?"),
        ("🗺️", "Maluku dulu gimana?"),
        ("⚔️", "Dampak kolonialisme")
    ]
    for icon, ex in examples:
        if st.button(f"{icon} {ex}", key=ex, use_container_width=True):
            st.session_state.ex_q = ex
    
    st.markdown("---")
    
    st.markdown("### 🕒 Riwayat Chat")
    
    if "chat_hist" not in st.session_state:
        st.session_state.chat_hist = load_history()
    
    if st.session_state.chat_hist:
        recent = st.session_state.chat_hist[-5:]
        st.caption(f"📊 Total: {len(st.session_state.chat_hist)} percakapan")
        
        for c in reversed(recent):
            with st.expander(f"🕐 {c['ts']}", expanded=False):
                st.markdown(f"**Q:** {c['q'][:60]}{'...' if len(c['q']) > 60 else ''}")
                st.markdown(f"**A:** {c['a'][:60]}{'...' if len(c['a']) > 60 else ''}")
        
        col1, col2 = st.columns(2)
        with col1:
            exp = export_history()
            st.download_button("💾 Export", exp, 
                file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
                use_container_width=True)
        with col2:
            if st.button("🗑️ Hapus", use_container_width=True):
                st.session_state.chat_hist = []
                save_history([])
                st.success("Riwayat dihapus!")
                st.rerun()
    else:
        st.info("💬 Belum ada riwayat")
    
    st.markdown("---")
    
    if st.button("🔄 Reset Chat Session", use_container_width=True):
        st.session_state.msgs = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 10px; background: linear-gradient(135deg, #fef9f3, #fef3e8); border-radius: 10px;">
    <b>👩‍💻 Dibuat oleh</b><br>
    Ilmiaty Khairunnisa<br>
    <small>Sanbercode 2025</small>
    </div>
    """, unsafe_allow_html=True)

# Init LLM & RAG
llm = init_llm(llm_typ, api_key, mdl)

if llm:
    qa, docs = setup_rag(llm)
    
    # Stats
    if docs:
        st.markdown("### 📊 Statistik Real-time")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="stat"><div class="num">{len(docs)}</div><div class="lbl">📚 Artikel</div></div>', 
                unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat"><div class="num">{len(st.session_state.get("chat_hist", []))}</div><div class="lbl">💬 Total Chat</div></div>', 
                unsafe_allow_html=True)
        with c3:
            model_icon = {"Ollama": "💻", "OpenAI": "🤖", "Anthropic": "🧠", "Google": "🔮"}
            icon = model_icon.get(llm_typ.split()[0], "⚡")
            st.markdown(f'<div class="stat"><div class="num">{icon}</div><div class="lbl">{llm_typ.split()[0]}</div></div>', 
                unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Chat
    if qa:
        if "msgs" not in st.session_state:
            st.session_state.msgs = []
            welcome_msg = """Halo! 👋 Selamat datang di **Chatbot Rempah Nusantara**!

Aku siap membantu kamu menjelajahi sejarah perdagangan rempah-rempah Indonesia. 

🌟 **Topik yang bisa kamu tanyakan:**
• Sejarah VOC dan kolonialisme
• Jenis rempah: Pala, Cengkih, Lada
• Jalur perdagangan rempah
• Kepulauan Maluku & Banda
• Dampak ekonomi dan politik

Yuk, mulai bertanya atau klik contoh di sidebar! 😊"""
            st.session_state.msgs.append({
                "role": "bot",
                "text": welcome_msg,
                "src": []
            })
        
        if "ex_q" in st.session_state:
            q = st.session_state.ex_q
            del st.session_state.ex_q
        else:
            q = None
        
        for m in st.session_state.msgs:
            if m["role"] == "user":
                st.markdown(f'<div class="umsg"><b>👤 Kamu:</b><br>{m["text"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="amsg"><b>🤖 Bot Rempah:</b><br>{m["text"]}</div>', unsafe_allow_html=True)
                if m.get("src"):
                    src_html = '<div class="src"><b>📚 Sumber Wikipedia:</b><br>'
                    for s in m["src"]:
                        lnk = get_wiki_link(s)
                        if lnk:
                            src_html += f'<a href="{lnk}" target="_blank">📖 {s}</a>'
                    src_html += '</div>'
                    st.markdown(src_html, unsafe_allow_html=True)
        
        if not q:
            q = st.chat_input("💬 Ketik pertanyaanmu tentang rempah di sini...")
        
        if q:
            st.session_state.msgs.append({"role": "user", "text": q})
            
            ql = q.lower().strip()
            ans = ""
            srcs = []
            
            if ql in ["halo", "hai", "hi", "hello"]:
                ans = "Hai! 👋 Ada yang mau ditanya tentang rempah Indonesia? Aku siap bantu!"
            elif "siapa kamu" in ql or "kamu siapa" in ql:
                ans = f"""Aku **Chatbot Rempah Nusantara** 🌶️

Dibangun menggunakan:
• 🤖 LLM: {llm_typ} ({mdl})
• 📚 Data: Wikipedia Indonesia
• 🧠 RAG Technology
• 💾 Vector Store: FAISS

Aku dikembangkan untuk membantu kamu belajar tentang sejarah rempah-rempah Indonesia!"""
            elif any(x in ql for x in ["makasih", "terima kasih", "thanks", "thx"]):
                ans = "Sama-sama! 😊 Seneng bisa bantu. Ada lagi yang mau ditanyain?"
            elif any(x in ql for x in ["apa kabar", "bagaimana kabar", "how are you"]):
                ans = "Aku baik! 🤗 Siap bantu kamu eksplorasi sejarah rempah. Mau tanya apa?"
            elif check_rempah(q):
                with st.spinner('🔍 Mencari informasi terbaik untukmu...'):
                    try:
                        res = qa.invoke({"query": q})
                        ans = res.get('result', "Maaf, aku belum menemukan info yang cocok. Coba tanya dengan cara lain?")
                        src_docs = res.get('source_documents', [])
                        srcs = list(set([d.metadata.get('title') for d in src_docs if d.metadata.get('title')]))
                    except Exception as e:
                        ans = f"Ups! Ada error nih: {str(e)}\n\nCoba lagi ya!"
            else:
                ans = f"""Hmm, pertanyaan **"{q}"** sepertinya bukan tentang rempah deh 🤔

**Aku spesialis di:**
🌶️ Sejarah rempah-rempah
🏛️ VOC & kolonialisme
🗺️ Jalur perdagangan
🌴 Maluku & Banda
💰 Ekonomi rempah

Mau tanya tentang topik di atas? Atau coba contoh pertanyaan di sidebar!"""
            
            st.session_state.msgs.append({"role": "bot", "text": ans, "src": srcs})
            add_history(q, ans, srcs)
            st.rerun()
    else:
        st.error("Setup RAG gagal")
else:
    st.warning("Konfigurasi LLM dulu di sidebar!")
    st.markdown("""
    ### Setup:
    **Ollama (Lokal):**
    ```bash
    curl -fsSL https://ollama.ai/install.sh | sh
    ollama pull llama3
    ollama serve
    ```
    
    **Cloud LLMs:** Daftar dan ambil API key dari provider yang dipilih.
    """)