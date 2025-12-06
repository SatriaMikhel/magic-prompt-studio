import streamlit as st
import io
import os
import sqlite3
import uuid
import pandas as pd
import base64
import re
import google.generativeai as genai
from datetime import datetime
from PIL import Image

# --- 1. CONFIGURATION (WAJIB PALING ATAS) ---
st.set_page_config(
    page_title="Magic Prompt Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- 2. API KEY HANDLING ---
api_key = None
if "GOOGLE_API_KEY" in st.secrets:
    api_key = st.secrets["GOOGLE_API_KEY"]

# --- 3. LUXURY UI STYLING (CSS) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
        max-width: 950px;
    }

    /* Upload Area */
    .stFileUploader {
        border: 2px dashed #4c4c4c;
        border-radius: 15px;
        padding: 40px;
        background-color: #1a1a1a;
        transition: border 0.3s;
        text-align: center;
    }
    .stFileUploader:hover {
        border-color: #8b5cf6;
    }

    /* Gradient Button */
    .stButton>button {
        background: linear-gradient(135deg, #8b5cf6 0%, #d946ef 100%);
        color: white;
        border: none;
        padding: 16px 32px;
        border-radius: 12px;
        font-size: 1.1rem;
        font-weight: 600;
        box-shadow: 0 10px 25px -5px rgba(139, 92, 246, 0.5);
        transition: all 0.2s;
        width: 100%;
        margin-top: 10px;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 20px 25px -5px rgba(139, 92, 246, 0.6);
    }

    /* Result Card */
    .result-card {
        background: #1e1e2e;
        border: 1px solid #2d2d42;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 30px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        display: flex;
        gap: 24px;
        flex-wrap: wrap;
    }
    
    .card-image {
        flex: 1;
        min-width: 250px;
        max-width: 300px;
    }
    .card-image img {
        width: 100%;
        border-radius: 12px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
    }

    .card-content {
        flex: 2;
        min-width: 300px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }

    .prompt-box {
        background: #11111b;
        border: 1px solid #313248;
        padding: 16px;
        border-radius: 8px;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
        color: #a6accd;
        line-height: 1.6;
        margin-top: 12px;
        flex-grow: 1;
    }

    /* Badges & Palette */
    .meta-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 10px;
        flex-wrap: wrap;
    }
    
    .badge {
        background-color: #313248;
        color: #cdd6f4;
        padding: 6px 12px;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        border: 1px solid #45475a;
    }
    
    .color-dot {
        width: 20px;
        height: 20px;
        border-radius: 50%;
        display: inline-block;
        border: 2px solid rgba(255,255,255,0.2);
        cursor: pointer;
    }
    
    .palette-container {
        display: flex;
        gap: 8px;
        background: #181825;
        padding: 6px 12px;
        border-radius: 20px;
        align-items: center;
        border: 1px solid #313248;
    }
</style>
""", unsafe_allow_html=True)

# --- 4. BACKEND LOGIC ---
HISTORY_FOLDER = "history_images"
DB_FILE = "prompt_history.db"

if not os.path.exists(HISTORY_FOLDER): os.makedirs(HISTORY_FOLDER)

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    # Create tables safely
    c.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id TEXT PRIMARY KEY, timestamp TEXT, image_filename TEXT,
            original_prompt TEXT, midjourney_prompt TEXT, aspect_ratio TEXT,
            model_used TEXT, detected_font TEXT
        )
    ''')
    try:
        c.execute("ALTER TABLE history ADD COLUMN detected_font TEXT")
    except: pass
    conn.commit()
    conn.close()

init_db()

def process_image(image_file):
    img = Image.open(image_file)
    if img.mode != 'RGB': img = img.convert('RGB')
    max_size = 1024
    if max(img.size) > max_size:
        ratio = max_size / max(img.size)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    return img

def image_to_base64(image):
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode()

def get_first_available_model(api_key):
    try:
        genai.configure(api_key=api_key)
        all_models = list(genai.list_models())
        valid_models = [m.name for m in all_models if 'generateContent' in m.supported_generation_methods]
        if not valid_models: return None
        for m in valid_models:
            if 'flash' in m: return m
        for m in valid_models:
            if 'pro' in m: return m
        return valid_models[0]
    except: return None

def get_gemini_analysis_plus(api_key, manual_model, image_obj, custom_instruction):
    genai.configure(api_key=api_key)
    active_model = manual_model
    if not active_model:
        detected = get_first_available_model(api_key)
        active_model = detected if detected else "models/gemini-1.5-flash"
    
    try:
        model = genai.GenerativeModel(model_name=active_model, system_instruction=custom_instruction)
        response = model.generate_content(["Analyze this image.", image_obj])
        return response.text, active_model
    except Exception as e:
        return f"Error: {str(e)}", active_model

def parse_ai_response(text):
    # 1. Colors
    hex_colors = re.findall(r'#(?:[0-9a-fA-F]{3}){1,2}\b', text)
    unique_colors = list(dict.fromkeys(hex_colors))[:5]
    
    # 2. Font
    font_match = re.search(r'Font:\s*(.*)', text, re.IGNORECASE)
    detected_font = font_match.group(1).strip() if font_match else "Unknown"
    
    # 3. Clean Prompt
    clean_text = re.sub(r'Colors:.*', '', text, flags=re.IGNORECASE)
    clean_text = re.sub(r'Font:.*', '', clean_text, flags=re.IGNORECASE)
    clean_text = re.sub(r'#(?:[0-9a-fA-F]{3}){1,2}\b', '', clean_text)
    clean_text = clean_text.strip().strip(',').strip()
    
    return clean_text, unique_colors, detected_font

def save_to_history(image_obj, raw_prompt, mj_prompt, ar_param, model_name, detected_font):
    unique_id = str(uuid.uuid4())
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    filename = f"{unique_id}.jpg"
    filepath = os.path.join(HISTORY_FOLDER, filename)
    image_obj.save(filepath, format="JPEG", quality=95)
    
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    try:
        c.execute('INSERT INTO history (id, timestamp, image_filename, original_prompt, midjourney_prompt, aspect_ratio, model_used, detected_font) VALUES (?, ?, ?, ?, ?, ?, ?, ?)', 
                (unique_id, timestamp, filename, raw_prompt, mj_prompt, ar_param, model_name, detected_font))
        conn.commit()
    except: pass
    conn.close()

# --- 5. MAIN UI ---

def main():
    st.markdown("<h1 style='text-align: center; margin-bottom: 10px;'>✨ Magic Prompt Studio</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #888; margin-bottom: 40px;'>Upload Foto/Poster/Desain. Dapatkan Prompt Paling Akurat.</p>", unsafe_allow_html=True)

    # --- SIDEBAR ---
    with st.sidebar:
        st.header("⚙️ Configuration")
        global api_key
        if api_key:
            st.success("✅ API Key Ready")
        else:
            api_key = st.text_input("Google API Key", type="password")
        
        with st.expander("🛠️ Advanced Controls"):
            mj_stylize = st.slider("Stylize (--s)", 0, 1000, 250)
            mj_chaos = st.slider("Chaos (--c)", 0, 100, 0)
            # Negative Prompt dibuat minimal agar tidak menghapus efek artistik
            mj_no = st.text_area("Negative Prompt (--no)", "watermark, bad anatomy, deformed, ugly", height=70)
            manual_model_input = st.text_input("Model Override", placeholder="Auto-Detect")
            
            # --- THE ULTIMATE SYSTEM PROMPT (FORENSIC LEVEL) ---
            system_prompt = """
            Bertindaklah sebagai Senior Prompt Engineer untuk Midjourney v6 & Analis Visual Forensik.
            Tugas Anda adalah membuat prompt yang dapat mereproduksi gambar input SECARA IDENTIK.

            LAKUKAN ANALISIS DETEKSI OTOMATIS:
            
            1. **DETEKSI MEDIA (Sangat Penting):**
               - Apakah ini **Foto Nyata**? Jika ya, sebutkan "Raw photo, shot on 35mm, realistic, film grain".
               - Apakah ini **Poster Film**? Sebutkan "Movie poster layout, cinematic typography".
               - Apakah ini **Ilustrasi**? Sebutkan "Digital illustration, vector style, flat color".
            
            2. **ANALISIS "CACAT" OPTIK (Kejujuran Visual):**
               - Jangan perbaiki gambar! Jika gelap, tulis "Low key lighting, underexposed".
               - Jika buram/blur, tulis "Motion blur, bokeh, out of focus, soft focus".
               - Jika ada noise, tulis "High ISO noise, film grain, gritty texture".
            
            3. **ANALISIS TEKS & LAYOUT:**
               - Jika ada teks, tulis: text "ISI TEKS" [Posisi] [Warna] [Gaya Font].
            
            4. **STRUKTUR OUTPUT (Wajib dipatuhi):**
               [JENIS MEDIA], [SUBJEK UTAMA], [LINGKUNGAN], [PENCAHAYAAN & ATMOSFER], [DETAIL TEKNIS KAMERA/RENDER], [TEKS/LAYOUT]

            Format Output Tambahan:
            Colors: #HEX1, #HEX2, #HEX3, #HEX4, #HEX5
            Font: [Nama Font / Gaya Tipografi / "None"]
            """

    # --- UPLOAD ---
    uploaded_files = st.file_uploader(" ", type=["jpg", "png", "webp", "jpeg"], accept_multiple_files=True, label_visibility="collapsed")

    if uploaded_files:
        st.write("")
        c1, c2, c3 = st.columns([1, 2, 1])
        with c2:
            generate_btn = st.button("✨ Generate Analysis")

        if generate_btn:
            if not api_key:
                st.toast("⚠️ API Key Missing!", icon="🔒")
            else:
                st.markdown("---")
                progress_bar = st.progress(0)
                
                for i, uploaded_file in enumerate(uploaded_files):
                    img = process_image(uploaded_file)
                    
                    # Call AI
                    raw_response, used_model = get_gemini_analysis_plus(api_key, manual_model_input, img, system_prompt)
                    
                    if "Error" not in raw_response:
                        clean_prompt, colors, detected_font = parse_ai_response(raw_response)
                        
                        w, h = img.size
                        ratio = w/h
                        if ratio > 1.6: ar = "--ar 16:9"
                        elif ratio > 1.2: ar = "--ar 3:2"
                        elif ratio < 0.6: ar = "--ar 9:16"
                        elif ratio < 0.8: ar = "--ar 2:3"
                        else: ar = "--ar 1:1"
                        
                        params = f"{ar} --s {mj_stylize} --c {mj_chaos} --v 6.0"
                        if mj_no: params += f" --no {mj_no}"
                        final_output = f"{clean_prompt} {params}"
                        
                        save_to_history(img, clean_prompt, final_output, ar, used_model, detected_font)
                        img_b64 = image_to_base64(img)
                        
                        palette_html = ""
                        for color in colors:
                            palette_html += f'<div class="color-dot" style="background-color: {color};" title="{color}"></div>'
                        if not palette_html: palette_html = "<span style='color:#666; font-size:0.8em;'>No colors</span>"

                        # DISPLAY CARD
                        st.markdown(f"""
                        <div class="result-card">
                            <div class="card-image">
                                <img src="data:image/jpeg;base64,{img_b64}">
                            </div>
                            <div class="card-content">
                                <div class="meta-row">
                                    <span class="badge" style="background:#8b5cf6; color:white;">PROMPT FOTO</span>
                                    <span class="badge">{ar.replace('--ar ', 'AR ')}</span>
                                    <div class="palette-container">{palette_html}</div>
                                </div>
                                <div class="meta-row">
                                    <span class="badge" style="border:1px solid #64748b; background:transparent;">🔤 {detected_font}</span>
                                </div>
                                <div class="prompt-box">
                                    {final_output}
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.code(final_output, language="text")
                            
                    else:
                        st.error(f"Failed: {raw_response}")
                    
                    progress_bar.progress((i + 1) / len(uploaded_files))
                
                st.success("Selesai!")

    # --- HISTORY ---
    st.markdown("<br><hr><h4 style='text-align: center; color: #666;'>Recent Library</h4>", unsafe_allow_html=True)
    conn = sqlite3.connect(DB_FILE)
    try:
        df = pd.read_sql_query("SELECT * FROM history ORDER BY timestamp DESC LIMIT 5", conn)
        if not df.empty:
            df_display = df[['timestamp', 'midjourney_prompt', 'aspect_ratio', 'detected_font']].rename(columns={'midjourney_prompt': 'Prompt', 'detected_font': 'Font'})
            st.dataframe(df_display, use_container_width=True, hide_index=True)
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("Download History (CSV)", csv, "prompts.csv", "text/csv")
    except: pass
    conn.close()

if __name__ == "__main__":
    main()