"""Streamlit frontend for Iraqi Law Chatbot - Fantastic Premium Design."""
import streamlit as st
import requests
import os
import base64
from typing import Optional
from pathlib import Path

# Cache the logo as base64
@st.cache_data
def get_logo_base64():
    logo_path = Path(__file__).parent / "logo-circle.jpg"
    if logo_path.exists():
        with open(logo_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return None

# API Configuration - supports environment variable for deployment
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

# Page configuration
st.set_page_config(
    page_title="المساعد القانوني العراقي",
    page_icon="⚖️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Fantastic Premium CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@300;400;500;700;800&display=swap');

    * { font-family: 'Tajawal', sans-serif !important; }
    #MainMenu, footer, header { visibility: hidden; }
    .stDeployButton { display: none; }

    /* Animated gradient background */
    .stApp {
        background: linear-gradient(-45deg, #0f0c29, #302b63, #24243e, #0f0c29);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
        min-height: 100vh;
    }

    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .main .block-container { padding: 1.5rem; max-width: 950px; }

    /* Glassmorphism Header */
    .hero-glass {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 24px;
        padding: 2rem;
        margin-bottom: 1.5rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }

    .hero-glass::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(45deg, transparent, rgba(255,255,255,0.1), transparent);
        transform: rotate(45deg);
        animation: shimmer 3s infinite;
    }

    @keyframes shimmer {
        0% { transform: translateX(-100%) rotate(45deg); }
        100% { transform: translateX(100%) rotate(45deg); }
    }

    .hero-glass h1 {
        color: #fff !important;
        font-size: 2.2rem !important;
        font-weight: 800 !important;
        margin: 0 !important;
        text-shadow: 0 4px 30px rgba(0,0,0,0.3);
        position: relative;
        z-index: 1;
    }

    .hero-glass .subtitle {
        color: rgba(255,255,255,0.8);
        font-size: 1rem;
        margin: 0.5rem 0 1rem 0;
        position: relative;
        z-index: 1;
    }

    /* Animated Logo */
    .logo-container {
        width: 150px;
        height: 150px;
        margin: 0 auto 1.5rem auto;
        border-radius: 50%;
        display: block;
        box-shadow: 0 15px 50px rgba(102, 126, 234, 0.5);
        animation: float 3s ease-in-out infinite;
        position: relative;
        z-index: 1;
        overflow: hidden;
        border: 4px solid rgba(255, 255, 255, 0.3);
        text-align: center;
    }

    .logo-container img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        border-radius: 50%;
        display: block;
    }

    @keyframes float {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-10px); }
    }

    /* Badge row */
    .badge-row {
        display: flex;
        justify-content: center;
        gap: 1rem;
        flex-wrap: wrap;
        position: relative;
        z-index: 1;
    }

    .badge {
        padding: 0.5rem 1.2rem;
        border-radius: 30px;
        font-size: 0.85rem;
        font-weight: 500;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }

    .badge-ai {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #fff;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }

    .badge-status {
        background: rgba(16, 185, 129, 0.2);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }

    .badge-status.offline {
        background: rgba(239, 68, 68, 0.2);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }

    .pulse-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: currentColor;
        animation: pulse 2s infinite;
    }

    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.5; transform: scale(1.2); }
    }

    /* Glass Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    /* Chat Area */
    .chat-glass {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        min-height: 320px;
        max-height: 420px;
        overflow-y: auto;
    }

    .chat-glass::-webkit-scrollbar { width: 6px; }
    .chat-glass::-webkit-scrollbar-track { background: rgba(255,255,255,0.05); border-radius: 3px; }
    .chat-glass::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.2); border-radius: 3px; }

    /* Messages */
    .msg-row {
        display: flex;
        gap: 12px;
        margin-bottom: 1.2rem;
        animation: slideUp 0.4s ease;
    }

    @keyframes slideUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .msg-row.user { flex-direction: row-reverse; }

    .msg-avatar {
        width: 42px;
        height: 42px;
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
        flex-shrink: 0;
    }

    .msg-avatar.user {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        box-shadow: 0 4px 15px rgba(245, 87, 108, 0.3);
    }

    .msg-avatar.bot {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }

    .msg-bubble {
        max-width: 78%;
        padding: 1rem 1.2rem;
        border-radius: 18px;
        line-height: 1.8;
        font-size: 0.95rem;
    }

    .msg-bubble.user {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: #fff;
        border-bottom-right-radius: 6px;
        text-align: right;
        direction: rtl;
    }

    .msg-bubble.bot {
        background: rgba(255, 255, 255, 0.1);
        color: #fff;
        border-bottom-left-radius: 6px;
        text-align: right;
        direction: rtl;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Input styling */
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.1) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 14px !important;
        padding: 1rem 1.2rem !important;
        color: #fff !important;
        font-size: 1rem !important;
        direction: rtl;
        text-align: right;
        transition: all 0.3s ease;
    }

    .stTextInput > div > div > input::placeholder { color: rgba(255,255,255,0.5) !important; }
    .stTextInput > div > div > input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 20px rgba(102, 126, 234, 0.3) !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 0.9rem 2rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4) !important;
    }

    /* Quick Questions */
    .quick-glass {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        text-align: center;
    }

    .quick-glass h3 {
        color: #fff !important;
        margin: 0 0 0.5rem 0 !important;
        font-size: 1.1rem !important;
    }

    .quick-glass p {
        color: rgba(255,255,255,0.6) !important;
        margin: 0 0 1rem 0 !important;
        font-size: 0.9rem !important;
    }

    /* Result Cards */
    .result-glass {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 1rem 1.2rem;
        margin: 0.6rem 0;
        direction: rtl;
        text-align: right;
        transition: all 0.3s ease;
        border-right: 3px solid #667eea;
    }

    .result-glass:hover {
        transform: translateX(-5px);
        background: rgba(255, 255, 255, 0.12);
    }

    .result-glass strong { color: #a78bfa; }
    .result-glass p { color: rgba(255,255,255,0.7); font-size: 0.9rem; margin: 0.5rem 0 0 0; line-height: 1.6; }

    /* Analysis Cards */
    .analysis-glass {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 1.5rem;
        margin: 1rem 0;
        direction: rtl;
        text-align: right;
    }

    .analysis-glass h3 {
        color: #a78bfa !important;
        margin: 0 0 1rem 0 !important;
        font-size: 1.1rem !important;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Topic Tags */
    .topic-tag {
        display: inline-block;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.3) 0%, rgba(118, 75, 162, 0.3) 100%);
        color: #c4b5fd;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-size: 0.85rem;
        margin: 0.2rem;
        border: 1px solid rgba(167, 139, 250, 0.3);
    }

    /* Note Items */
    .note-glass {
        background: rgba(251, 191, 36, 0.1);
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
        border-right: 3px solid #fbbf24;
        color: #fcd34d;
        font-size: 0.9rem;
    }

    /* Law Cards */
    .law-glass {
        background: rgba(16, 185, 129, 0.1);
        border-radius: 16px;
        padding: 1rem 1.2rem;
        margin: 0.6rem 0;
        border-right: 3px solid #10b981;
    }

    .law-glass strong { color: #34d399; }
    .law-glass p { color: rgba(255,255,255,0.7); font-size: 0.85rem; margin: 0.5rem 0 0 0; }
    .law-glass .score {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: #fff;
        padding: 0.25rem 0.6rem;
        border-radius: 8px;
        font-size: 0.75rem;
        float: left;
    }

    /* Upload Area */
    .stFileUploader > div {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 2px dashed rgba(255, 255, 255, 0.2) !important;
        border-radius: 16px !important;
    }

    .stFileUploader > div:hover {
        border-color: #667eea !important;
    }

    /* Footer */
    .footer-glass {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 1.5rem;
        margin-top: 1.5rem;
        text-align: center;
    }

    .footer-logo {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 12px;
        margin-bottom: 1rem;
    }

    .footer-logo .icon {
        width: 45px;
        height: 45px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.4rem;
    }

    .footer-logo h3 { color: #fff !important; margin: 0 !important; font-size: 1.1rem !important; }

    .footer-warning {
        background: rgba(251, 191, 36, 0.15);
        border: 1px solid rgba(251, 191, 36, 0.3);
        color: #fcd34d;
        padding: 0.7rem 1.2rem;
        border-radius: 12px;
        font-size: 0.85rem;
        margin: 1rem auto;
        max-width: 480px;
    }

    .footer-text { color: rgba(255,255,255,0.4); font-size: 0.8rem; margin: 0.3rem 0; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 14px;
        padding: 0.3rem;
        gap: 0.3rem;
    }

    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: rgba(255,255,255,0.6);
        border-radius: 10px;
        padding: 0.6rem 1.2rem;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: #fff !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.08) !important;
        border-radius: 12px !important;
        color: #fff !important;
        direction: rtl;
    }

    /* Spinner */
    .stSpinner > div { border-top-color: #667eea !important; }

    /* Success/Error/Info messages */
    .stSuccess, .stError, .stInfo {
        background: rgba(255,255,255,0.1) !important;
        border-radius: 12px !important;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "upload_result" not in st.session_state:
        st.session_state.upload_result = None
    if "analysis_result" not in st.session_state:
        st.session_state.analysis_result = None


@st.cache_data(ttl=30)
def call_api_cached(endpoint: str) -> dict:
    """Cached API calls for GET requests (health check)."""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except:
        return {"error": "Connection failed"}


def call_api(endpoint: str, method: str = "GET", data: Optional[dict] = None, files: dict = None) -> dict:
    url = f"{API_BASE_URL}{endpoint}"
    try:
        if method == "GET":
            # Use cached version for health checks
            if endpoint == "/health":
                return call_api_cached(endpoint)
            response = requests.get(url, timeout=30)
        elif method == "POST":
            if files:
                response = requests.post(url, files=files, timeout=120)
            else:
                response = requests.post(url, json=data, timeout=60)
        else:
            return {"error": "Invalid method"}
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "لا يمكن الاتصال بالخادم"}
    except requests.exceptions.Timeout:
        return {"error": "انتهت مهلة الطلب"}
    except Exception as e:
        return {"error": str(e)}


def render_message(role: str, content: str, sources: list = None):
    if role == "user":
        st.markdown(f"""
        <div class="msg-row user">
            <div class="msg-avatar user">👤</div>
            <div class="msg-bubble user">{content}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="msg-row">
            <div class="msg-avatar bot">🤖</div>
            <div class="msg-bubble bot">{content}</div>
        </div>
        """, unsafe_allow_html=True)

        if sources:
            with st.expander("📚 المصادر القانونية", expanded=False):
                for src in sources:
                    name = src.get("document_name", "")
                    score = src.get("relevance_score", src.get("score", 0))
                    text = src.get("text_preview", src.get("text", ""))[:150]
                    st.markdown(f"""
                    <div class="result-glass">
                        <strong>{name}</strong> - {score:.0%}
                        <p>{text}...</p>
                    </div>
                    """, unsafe_allow_html=True)


def render_chat_tab():
    if not st.session_state.messages:
        st.markdown("""
        <div class="quick-glass">
            <h3>✨ مرحباً بك في المساعد القانوني</h3>
            <p>اختر سؤالاً للبدء أو اكتب سؤالك الخاص</p>
        </div>
        """, unsafe_allow_html=True)

        questions = [
            "ما هي حقوق ذوي الإعاقة؟",
            "شروط الزواج في القانون العراقي",
            "قانون العمل والضمان",
            "حقوق المرأة في القانون",
        ]

        cols = st.columns(2)
        for i, q in enumerate(questions):
            with cols[i % 2]:
                if st.button(q, key=f"q_{i}", use_container_width=True):
                    st.session_state.messages.append({"role": "user", "content": q})
                    with st.spinner("🔍 جاري البحث..."):
                        resp = call_api("/chat", "POST", {"query": q})
                    if "error" not in resp:
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": resp.get("message", ""),
                            "sources": resp.get("sources", []),
                        })
                    st.rerun()

    if st.session_state.messages:
        st.markdown('<div class="chat-glass">', unsafe_allow_html=True)
        for msg in st.session_state.messages:
            render_message(msg["role"], msg["content"], msg.get("sources"))
        st.markdown('</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input("سؤال", placeholder="اكتب سؤالك القانوني هنا...", label_visibility="collapsed", key="chat_input")
    with col2:
        send = st.button("إرسال", key="send_chat", use_container_width=True)

    if send and user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.spinner("🤖 جاري التحليل..."):
            resp = call_api("/chat", "POST", {"query": user_input})
        if "error" in resp:
            st.error(resp["error"])
        else:
            st.session_state.messages.append({
                "role": "assistant",
                "content": resp.get("message", ""),
                "sources": resp.get("sources", []),
            })
        st.rerun()

    if st.session_state.messages:
        if st.button("🗑️ مسح المحادثة", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def render_upload_tab():
    st.markdown("""
    <div class="analysis-glass">
        <h3>📤 رفع وتحليل الوثائق</h3>
        <p style="color:rgba(255,255,255,0.6); margin:0;">ارفع ملف PDF لتحليله ومعرفة القوانين العراقية ذات الصلة</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "اختر ملف PDF",
        type=["pdf"],
        help="يدعم النظام ملفات PDF النصية والممسوحة ضوئياً",
        label_visibility="collapsed",
    )

    if uploaded_file:
        if st.button("📄 رفع وتحليل الملف", use_container_width=True):
            with st.spinner("⏳ جاري رفع الملف واستخراج النص..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                upload_resp = call_api("/upload", "POST", files=files)

            if "error" in upload_resp:
                st.error(f"❌ {upload_resp['error']}")
            else:
                st.session_state.upload_result = upload_resp
                st.success(f"✅ تم رفع: {upload_resp['filename']}")
                st.info(f"📄 الصفحات: {upload_resp['page_count']} | OCR: {'نعم' if upload_resp['used_ocr'] else 'لا'}")

                with st.spinner("🔍 جاري تحليل الوثيقة..."):
                    text = upload_resp.get("extracted_text", "")
                    if len(text) > 10:
                        analysis_resp = call_api("/analyze", "POST", {"text": text, "top_k": 5})
                        if "error" not in analysis_resp:
                            st.session_state.analysis_result = analysis_resp

                st.rerun()

    if st.session_state.upload_result:
        with st.expander("📝 النص المستخرج", expanded=False):
            st.text_area("النص", value=st.session_state.upload_result.get("extracted_text", ""), height=200, label_visibility="collapsed")

    if st.session_state.analysis_result:
        analysis = st.session_state.analysis_result

        st.markdown(f"""
        <div class="analysis-glass">
            <h3>📊 ملخص التحليل</h3>
            <p style="color:#fff;"><strong>نوع الوثيقة:</strong> {analysis.get('document_type', 'غير محدد')}</p>
            <p style="color:rgba(255,255,255,0.7);">{analysis.get('summary', '')}</p>
        </div>
        """, unsafe_allow_html=True)

        topics = analysis.get("key_topics", [])
        if topics:
            topics_html = " ".join([f'<span class="topic-tag">{t}</span>' for t in topics])
            st.markdown(f"""
            <div class="analysis-glass">
                <h3>🏷️ المواضيع الرئيسية</h3>
                {topics_html}
            </div>
            """, unsafe_allow_html=True)

        notes = analysis.get("legal_notes", [])
        if notes:
            notes_html = "".join([f'<div class="note-glass">⚠️ {note}</div>' for note in notes])
            st.markdown(f"""
            <div class="analysis-glass">
                <h3>📋 ملاحظات قانونية</h3>
                {notes_html}
            </div>
            """, unsafe_allow_html=True)

        laws = analysis.get("related_laws", [])
        if laws:
            st.markdown('<div class="analysis-glass"><h3>⚖️ القوانين ذات الصلة</h3></div>', unsafe_allow_html=True)
            for law in laws:
                score = law.get("relevance_score", 0)
                st.markdown(f"""
                <div class="law-glass">
                    <strong>{law.get('document_name', '')}</strong>
                    <span class="score">{score:.0%}</span>
                    <p>{law.get('text', '')[:300]}...</p>
                </div>
                """, unsafe_allow_html=True)

        if st.button("🗑️ مسح النتائج", use_container_width=True):
            st.session_state.upload_result = None
            st.session_state.analysis_result = None
            st.rerun()


def render_search_tab():
    st.markdown("""
    <div class="analysis-glass">
        <h3>🔍 البحث المتقدم</h3>
        <p style="color:rgba(255,255,255,0.6); margin:0;">ابحث في الوثائق القانونية العراقية</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([4, 1])
    with col1:
        search_q = st.text_input("بحث", placeholder="ابحث عن نص أو كلمة...", label_visibility="collapsed", key="search_input")
    with col2:
        search_btn = st.button("بحث", key="search_btn", use_container_width=True)

    if search_btn and search_q:
        with st.spinner("🔍 جاري البحث..."):
            results = call_api("/search", "POST", {"query": search_q, "top_k": 10})

        if "error" in results:
            st.error(results["error"])
        elif results.get("results"):
            st.success(f"✅ تم العثور على {results['total']} نتيجة")
            for i, r in enumerate(results["results"], 1):
                score = r.get('score', 0)
                doc = r.get('document_name', '')
                text = r.get('text', '')[:350]
                st.markdown(f"""
                <div class="result-glass">
                    <strong>{i}. {doc}</strong>
                    <span style="float:left; background:linear-gradient(135deg, #667eea 0%, #764ba2 100%); color:#fff; padding:4px 12px; border-radius:8px; font-size:0.8rem;">{score:.0%}</span>
                    <p>{text}...</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("لم يتم العثور على نتائج")


def main():
    init_session_state()

    health = call_api("/health")
    is_online = "error" not in health
    doc_count = health.get('document_count', 0) if is_online else 0

    status_class = "" if is_online else "offline"
    status_text = f"{doc_count:,} وثيقة" if is_online else "غير متصل"

    # Get logo
    logo_b64 = get_logo_base64()
    logo_html = f'<img src="data:image/jpeg;base64,{logo_b64}" alt="Logo">' if logo_b64 else '⚖️'

    st.markdown(f"""
    <div class="hero-glass">
        <div class="logo-container">{logo_html}</div>
        <h1>المساعد القانوني العراقي</h1>
        <p class="subtitle">نظام ذكي للبحث في القوانين العراقية وتحليل الوثائق</p>
        <div class="badge-row">
            <span class="badge badge-ai">🤖 مدعوم بالذكاء الاصطناعي</span>
            <span class="badge badge-status {status_class}"><span class="pulse-dot"></span> {status_text}</span>
        </div>
        <p style="color:rgba(255,255,255,0.5); font-size:0.85rem; margin-top:1rem; position:relative; z-index:1;">من تطوير <strong style="color:#a78bfa;">Algones</strong></p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["💬 المحادثة", "📤 رفع وتحليل", "🔍 البحث"])

    with tab1:
        render_chat_tab()
    with tab2:
        render_upload_tab()
    with tab3:
        render_search_tab()

    # Footer with logo
    footer_logo_html = f'<img src="data:image/jpeg;base64,{logo_b64}" alt="Logo" style="width:100%;height:100%;object-fit:cover;border-radius:12px;">' if logo_b64 else '⚖️'

    st.markdown(f"""
    <div class="footer-glass">
        <div class="footer-logo">
            <div class="icon">{footer_logo_html}</div>
            <h3>المساعد القانوني العراقي</h3>
        </div>
        <div class="footer-warning">
            ⚠️ تنويه: هذا النظام للاسترشاد فقط ولا يُغني عن الاستشارة القانونية المتخصصة
        </div>
        <p class="footer-text">المصدر: جريدة الوقائع العراقية الرسمية</p>
        <p class="footer-text">الإصدار 4.0 | جمهورية العراق 🇮🇶</p>
        <p style="color:#a78bfa; font-size:0.9rem; margin-top:1rem; font-weight:600;">
            ⚡ Powered by <span style="background:linear-gradient(135deg, #667eea 0%, #764ba2 100%); -webkit-background-clip:text; -webkit-text-fill-color:transparent; font-weight:800;">Algones</span>
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
