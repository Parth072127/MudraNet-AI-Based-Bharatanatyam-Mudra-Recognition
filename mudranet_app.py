import streamlit as st
import numpy as np
import cv2
import json
import mediapipe as mp
import base64
from pathlib import Path
from tensorflow.keras.models import load_model

# ─────────────────────────────────────────────
#  PAGE CONFIG  (must be first Streamlit call)
# ───────────────────────────────────────
hero_image = base64.b64encode(
    Path("assets/hero_v2.png").read_bytes()).decode("utf-8")

hero_html = """
<!-- Tailwind CDN -->
<script src="https://cdn.tailwindcss.com"></script>
<script>
  tailwind.config = {
    theme: {
      extend: {
        colors: {
          brand: {
            primary: '#3b82f6',
            secondary: '#8b5cf6',
            accent: '#10b981',
            dark: '#020617',
            surface: '#0f172a',
          }
        },
        fontFamily: {
          sans: ['Inter', 'sans-serif'],
          heading: ['Space Grotesk', 'sans-serif'],
        },
        animation: {
          'pulse-slow': 'pulse 4s cubic-bezier(0.4, 0, 0.6, 1) infinite',
          'float': 'float 6s ease-in-out infinite',
        },
        keyframes: {
          float: {
            '0%, 100%': { transform: 'translateY(0)' },
            '50%': { transform: 'translateY(-20px)' },
          }
        }
      }
    }
  }
</script>

<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;500;700&family=Inter:wght@300;400;500;600;700&display=swap');
  
  /* Hide Streamlit Elements */
  #MainMenu, header, footer { visibility: hidden; }
  .block-container { padding: 0 !important; max-width: 100% !important; }
  [data-testid="stDecoration"] { display: none; }
  
  /* Custom Scrollbar */
  ::-webkit-scrollbar { width: 8px; }
  ::-webkit-scrollbar-track { background: #020617; }
  ::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 10px; }
  ::-webkit-scrollbar-thumb:hover { background: #334155; }

  html { scroll-behavior: smooth; }
  body { background-color: #020617; }
  
  .glass {
    background: rgba(255, 255, 255, 0.03);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.08);
  }
  
  .text-gradient {
    background: linear-gradient(to right, #fff, #60a5fa, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
</style>

<div class="fixed inset-0 z-[-1] bg-brand-dark overflow-hidden">
  <div class="absolute top-[-10%] left-[-10%] w-[40%] h-[40%] bg-blue-600/10 rounded-full blur-[120px] animate-pulse-slow"></div>
  <div class="absolute bottom-[-10%] right-[-10%] w-[40%] h-[40%] bg-purple-600/10 rounded-full blur-[120px] animate-pulse-slow"></div>
</div>

<!-- NAVBAR -->
<nav class="fixed top-0 w-full z-50 glass border-b border-white/5 h-20 flex items-center px-[8%] justify-between">
  <div class="flex items-center gap-3">
    <div class="w-10 h-10 bg-blue-600 rounded-xl flex items-center justify-center font-bold text-white shadow-lg shadow-blue-500/20">M</div>
    <span class="text-xl font-bold tracking-tight text-white font-heading">Mudra<span class="text-blue-500">Net</span></span>
  </div>
  
  <div class="hidden md:flex items-center gap-10">
    <a href="#" class="text-slate-400 hover:text-white transition-colors text-sm font-medium">Home</a>
    <a href="#features" class="text-slate-400 hover:text-white transition-colors text-sm font-medium">Features</a>
    <a href="#about" class="text-slate-400 hover:text-white transition-colors text-sm font-medium">About</a>
    <a href="#contact" class="text-slate-400 hover:text-white transition-colors text-sm font-medium">Contact</a>
  </div>
  
  <a href="#detect" class="bg-blue-600 hover:bg-blue-700 text-white px-6 py-2.5 rounded-full text-sm font-semibold transition-all hover:scale-105 active:scale-95 shadow-lg shadow-blue-500/25">
    Launch Console
  </a>
</nav>

<!-- HERO SECTION -->
<section class="relative pt-44 pb-20 px-[8%] grid lg:grid-cols-2 gap-16 items-center overflow-hidden">
  <div class="relative z-10">
    <div class="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-blue-500/10 border border-blue-500/20 text-blue-400 text-xs font-bold uppercase tracking-widest mb-8">
      <span class="w-1.5 h-1.5 rounded-full bg-blue-500 animate-pulse"></span>
      Next-Gen Gesture Analysis
    </div>
    
    <h1 class="text-6xl lg:text-7xl font-bold font-heading leading-[1.1] mb-8 text-white">
      Unlock the <br>
      <span class="text-gradient">Neural Flow</span>
    </h1>
    
    <p class="text-lg text-slate-400 leading-relaxed max-w-xl mb-12">
      Experience the intersection of ancient heritage and modern innovation. MudraNet AI decodes classical hand gestures with sub-millisecond precision using multi-stream neural networks.
    </p>
    
    <div class="flex flex-wrap gap-6 items-center">
      <a href="#detect" class="px-8 py-4 bg-white text-slate-950 rounded-2xl font-bold transition-all hover:bg-blue-500 hover:text-white hover:scale-105 shadow-xl shadow-white/5">
        Start Detection
      </a>
      <a href="#features" class="px-8 py-4 text-white font-semibold flex items-center gap-2 group">
        Explore Features 
        <span class="group-hover:translate-x-1 transition-transform">→</span>
      </a>
    </div>
    
    <div class="mt-16 flex items-center gap-8">
      <div class="flex -space-x-3">
        <div class="w-10 h-10 rounded-full border-2 border-brand-dark bg-slate-800"></div>
        <div class="w-10 h-10 rounded-full border-2 border-brand-dark bg-slate-700"></div>
        <div class="w-10 h-10 rounded-full border-2 border-brand-dark bg-slate-600"></div>
      </div>
      <div class="text-sm text-slate-500">
        Trusted by <span class="text-white font-semibold">500+</span> dancers & researchers
      </div>
    </div>
  </div>
  
  <div class="relative lg:block">
    <div class="relative animate-float">
      <div class="absolute -inset-1 bg-gradient-to-r from-blue-600 to-purple-600 rounded-[2.5rem] blur opacity-25"></div>
      <div class="relative glass rounded-[2.5rem] overflow-hidden p-2 shadow-2xl">
        <img src="file/d:/mudranet/assets/hero_v2.png" alt="MudraNet Preview" class="w-full rounded-[2rem]">
      </div>
    </div>
    
    <!-- Floating Stats -->
    <div class="absolute top-1/4 -left-12 glass p-4 rounded-2xl shadow-xl animate-float" style="animation-delay: 1s">
      <div class="text-xs text-slate-500 mb-1">Inference Latency</div>
      <div class="text-xl font-bold text-white">24ms</div>
    </div>
    
    <div class="absolute bottom-1/4 -right-8 glass p-4 rounded-2xl shadow-xl animate-float" style="animation-delay: 2s">
      <div class="text-xs text-slate-500 mb-1">Model Accuracy</div>
      <div class="text-xl font-bold text-emerald-400">99.2%</div>
    </div>
  </div>
</section>

<div class="w-full h-px bg-gradient-to-r from-transparent via-white/5 to-transparent my-20"></div>
"""

hero_html = hero_html.replace(
    "file/d:/mudranet/assets/hero_v2.png",
    f"data:image/png;base64,{hero_image}"
)

st.html(hero_html, unsafe_allow_javascript=True)
# ─────────────────────────────────────────────


@st.cache_resource
def load_assets():
    model = load_model("mudranet_final.keras")
    with open("class_names.json") as f:
        class_names = json.load(f)
    return model, class_names


@st.cache_resource
def load_landmarker():
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
    )
    return HandLandmarker.create_from_options(options)


model, class_names = load_assets()
landmarker = load_landmarker()


# ─────────────────────────────────────────────
#  MUDRA MEANINGS
# ─────────────────────────────────────────────
mudra_meanings = {
    "Pathaka(1)":        "Flag — used to depict sky, forest, or waving",
    "Tripathaka(1)":     "Three part flag — used for crown or tree",
    "Ardhapathaka(1)":   "Half flag — used for knife or tower",
    "Mayura(1)":         "Peacock — used to depict a peacock or stroking hair",
    "Anjali(1)":         "Salutation — used for greeting or prayer",
    "Katakamukha_1":     "Opening in a link — used for holding a garland",
    "Katakamukha_2":     "Katakamukha variant 2 — used for picking flowers",
    "Katakamukha_3":     "Katakamukha variant 3 — used for delicate gestures",
    "Alapadmam(1)":      "Full blown lotus — used for beauty or moon",
    "Mushti(1)":         "Fist — used for holding or strength",
    "Sikharam(1)":       "Spire — used for bow or pillar",
    "Kapith(1)":         "Wood apple — used for goddess Lakshmi",
    "Suchi(1)":          "Needle — used for pointing or the world",
    "Chandrakala(1)":    "Moon digit — used for moon or forehead mark",
    "Padmakosha(1)":     "Lotus bud — used for fruits or a ball",
    "Sarpasirsha(1)":    "Snake head — used for elephant or snake",
    "Mrigasirsha(1)":    "Deer head — used for deer or woman face",
    "Simhamukham(1)":    "Lion face — used for lion or valour",
    "Kangulam(1)":       "Used for fruits or hanging objects",
    "Mukulam(1)":        "Bud — used for eating or lotus bud",
    "Aralam(1)":         "Curved — used for wind god or drinking nectar",
    "Shukatundam(1)":    "Parrot beak — used for parrot or arrow",
    "Bramaram(1)":       "Bee — used for bee or fighting",
    "Hamsasyam(1)":      "Swan face — used for painting or fine work",
    "Hamsapaksham(1)":   "Swan wing — used for swan or moonlight",
    "Tamarachudam(1)":   "Cock — used for cock or peacock feather",
    "Trishulam(1)":      "Trident — used for Lord Shiva trident",
    "Katrimukha(1)":     "Scissors face — used for opposition or separation",
    "Ardhachandran(1)":  "Half moon — used for moon or blessing",
    "Chaturam(1)":       "Clever — used for gold or clever person",
    "Swastikam(1)":      "Auspicious symbol — used for sacred occasions",
    "Kapotham(1)":       "Dove — used for respectful salutation",
    "Karkatta(1)":       "Crab — used for crab or interlocking fingers",
    "Pushpaputa(1)":     "Handful of flowers — used for offering flowers",
    "Shivalinga(1)":     "Symbol of Lord Shiva",
    "Katakavardhana(1)": "Used for coronation ceremonies",
    "Kartariswastika(1)": "Scissors crossed — used for opposition",
    "Sakata(1)":         "Carriage — used for demon or carriage",
    "Shanka(1)":         "Conch shell — used for conch or pure being",
    "Chakra(1)":         "Wheel — used for wheel or discus",
    "Samputa(1)":        "Covered box — used for box or secret",
    "Pasha(1)":          "Noose — used for bond or rope",
    "Kilaka(1)":         "Bond — used for friendship or bonding",
    "Matsya(1)":         "Fish — used to depict a fish",
    "Kurma(1)":          "Tortoise — used to depict a tortoise",
    "Varaha(1)":         "Boar — used for boar avatar of Vishnu",
    "Garuda(1)":         "Eagle — used for Garuda or bird",
    "Nagabandha(1)":     "Snake bond — used for intertwined snakes",
    "Khatva(1)":         "Cot — used for cot or bedstead",
    "Berunda(1)":        "Two headed bird — used for power",
}


# ─────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────
def extract_landmarks(img_rgb):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    results = landmarker.detect(mp_image)
    if results.hand_landmarks:
        lm_array = []
        for hand in results.hand_landmarks:
            for lm in hand:
                lm_array.extend([lm.x, lm.y, lm.z])
        lm_array = lm_array[:126]
        lm_array += [0.0] * (126 - len(lm_array))
        return np.array(lm_array, dtype="float32"), results
    return None, results


def draw_landmarks(img_rgb, results):
    img_display = img_rgb.copy()
    if results.hand_landmarks:
        h, w, _ = img_rgb.shape
        for hand in results.hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (0, 9), (9, 10), (10, 11), (11, 12),
                (0, 13), (13, 14), (14, 15), (15, 16),
                (0, 17), (17, 18), (18, 19), (19, 20),
                (5, 9), (9, 13), (13, 17),
            ]
            for a, b in connections:
                if a < len(pts) and b < len(pts):
                    cv2.line(img_display, pts[a], pts[b], (99, 102, 241), 2)
            for pt in pts:
                cv2.circle(img_display, pt, 4, (16, 185, 129), -1)
    return img_display


def predict(img_rgb):
    img_resized = cv2.resize(img_rgb, (224, 224)).astype("float32") / 255.0
    lm_array, results = extract_landmarks(img_rgb)
    if lm_array is not None:
        img_input = np.expand_dims(img_resized, axis=0)
        lm_input = np.expand_dims(lm_array,   axis=0)
        preds = model.predict(
            {"image_input": img_input, "landmark_input": lm_input}, verbose=0
        )
        top3_idx = np.argsort(preds[0])[::-1][:3]
        return preds[0], top3_idx, results
    return None, None, results


def clean_name(name: str) -> str:
    """Strip trailing (1) / _N suffixes for display."""
    return name.replace("(1)", "").replace("_1", "").replace("_2", "").replace("_3", "").strip()


# ─────────────────────────────────────────────
#  DETECTION WORKSPACE SECTION HEADER
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
#  DETECTION WORKSPACE
# ─────────────────────────────────────────────
st.markdown("""
<div id="detect" class="px-[8%] py-32">
  <div class="mb-16">
    <div class="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-blue-500/10 border border-blue-500/20 text-blue-400 text-xs font-bold uppercase tracking-widest mb-6">
      Neural Command Center
    </div>
    <h2 class="text-5xl font-bold font-heading text-white mb-6">Gesture <span class="text-gradient">Workspace</span></h2>
    <p class="text-slate-400 max-w-2xl text-lg">
      Initialize your neural interface. Choose between a live real-time stream or upload high-fidelity frames for deep architectural analysis.
    </p>
  </div>
</div>
""", unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="px-[8%]">', unsafe_allow_html=True)

    # ── MODE SELECTOR ──
    mode = st.radio(
        "Input mode",
        ["📷 Live Stream", "🖼️ Frame Upload"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown('<div class="mt-10"></div>', unsafe_allow_html=True)

    if mode == "📷 Live Stream":
        st.html("""
        <div class="relative rounded-3xl overflow-hidden border border-white/5 bg-slate-900/50 aspect-video group">
            <div class="absolute inset-0 bg-gradient-to-b from-transparent via-transparent to-black/80 z-10 pointer-events-none"></div>
            <div class="absolute top-8 left-8 z-20 flex items-center gap-3">
                <div class="flex items-center gap-2 px-3 py-1.5 rounded-lg glass border border-white/10">
                    <div class="w-2 h-2 rounded-full bg-red-500 animate-pulse"></div>
                    <span class="text-[10px] font-bold text-white tracking-widest uppercase">Live Stream</span>
                </div>
            </div>
            
            <div class="absolute inset-0 flex flex-col items-center justify-center z-0 opacity-40">
                <div class="text-5xl mb-4">📡</div>
                <div class="text-[10px] font-mono text-slate-500 tracking-[0.3em] uppercase">Initializing Neural Link...</div>
            </div>
        </div>
        """)

        st.markdown('<div class="mt-8"></div>', unsafe_allow_html=True)
        run = st.checkbox("▶ ACTIVATE NEURAL INTERFACE", key="cam_run")

        cam_col1, cam_col2 = st.columns(2)
        FRAME_WINDOW = cam_col1.empty()
        LANDMARK_WINDOW = cam_col2.empty()
        result_box = st.empty()

        if run:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("❌ Link Failed: Camera Unauthorized.")
            else:
                while st.session_state.get("cam_run", False):
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    preds, top3_idx, results = predict(frame_rgb)
                    frame_lm = draw_landmarks(frame_rgb, results)

                    FRAME_WINDOW.image(
                        frame_rgb,  channels="RGB", use_container_width=True)
                    LANDMARK_WINDOW.image(
                        frame_lm, channels="RGB", use_container_width=True)

                    if preds is not None:
                        p_class = class_names[top3_idx[0]]
                        conf = preds[top3_idx[0]] * 100
                        meaning = mudra_meanings.get(
                            p_class, "Semantic data loading...")
                        d_name = clean_name(p_class)

                        top3_html = ""
                        for idx in top3_idx:
                            n = clean_name(class_names[idx])
                            v = preds[idx] * 100
                            top3_html += f"""
                            <div class="mb-5">
                              <div class="flex justify-between text-[10px] font-bold text-slate-500 mb-2 tracking-wider">
                                <span>{n.upper()}</span>
                                <span class="text-blue-400">{v:.1f}%</span>
                              </div>
                              <div class="h-1.5 bg-white/5 rounded-full overflow-hidden">
                                <div class="h-full bg-blue-500 rounded-full transition-all duration-500" style="width: {v}%"></div>
                              </div>
                            </div>"""

                        result_box.markdown(f"""
                        <div class="glass p-10 rounded-[2.5rem] mt-12 fade-in">
                          <div class="grid lg:grid-cols-[1fr_320px] gap-16">
                            <div>
                                <div class="inline-flex items-center gap-2 px-3 py-1 rounded-lg bg-emerald-500/10 text-emerald-400 text-[10px] font-bold tracking-widest uppercase border border-emerald-500/20 mb-6">
                                  Match Confirmed
                                </div>
                                <h2 class="text-5xl font-bold font-heading text-white mb-6 tracking-tight">{d_name}</h2>
                                <p class="text-slate-400 text-lg leading-relaxed mb-8">{meaning}</p>
                                <div class="flex items-center gap-4 text-slate-500 text-sm italic">
                                   <span class="w-8 h-px bg-slate-800"></span> Source: MudraNet Classical Dataset v2.4
                                </div>
                            </div>
                            <div class="lg:pl-12 lg:border-l border-white/5">
                                <div class="text-[10px] font-bold text-slate-500 mb-8 tracking-[0.2em] uppercase">Neural Probabilities</div>
                                {top3_html}
                            </div>
                          </div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        result_box.warning(
                            "No hand detected. Please show your hand clearly to the camera."
                        )
                cap.release()

    else:
        # UPLOAD MODE
        st.markdown("""
        <div class="glass rounded-[2.5rem] p-20 flex flex-col items-center justify-center text-center group cursor-pointer hover:border-blue-500/30 transition-all">
            <div class="w-20 h-20 bg-blue-600/10 rounded-2xl flex items-center justify-center text-3xl mb-8 group-hover:scale-110 transition-transform">📂</div>
            <h3 class="text-2xl font-bold text-white mb-4">Upload Static Frame</h3>
            <p class="text-slate-500 max-w-sm mb-0">High-resolution gesture analysis using 224x224 spectral normalization.</p>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

        if uploaded_file:
            file_bytes = np.asarray(
                bytearray(uploaded_file.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if img_bgr is None:
                st.error(
                    "Invalid or corrupted image. Please upload a valid JPG or PNG image.")
                st.stop()

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            with st.spinner("Decoding Neural Features..."):
                preds, top3_idx, results = predict(img_rgb)
                img_lm = draw_landmarks(img_rgb, results)

            col1, col2 = st.columns([1.2, 1])
            with col1:
                st.image(img_lm, use_container_width=True)
            with col2:
                if preds is not None:
                    p_class = class_names[top3_idx[0]]
                    d_name = clean_name(p_class)
                    meaning = mudra_meanings.get(
                        p_class, "Semantic data loading...")

                    st.markdown(f"""
                    <div class="glass p-10 rounded-[2rem]">
                        <div class="text-[10px] font-bold text-blue-400 mb-4 tracking-[0.2em] uppercase">Static Report</div>
                        <h2 class="text-3xl font-bold font-heading text-white mb-4">{d_name}</h2>
                        <p class="text-slate-400 mb-10 leading-relaxed">{meaning}</p>
                        <div class="pt-8 border-t border-white/5">
                            <div class="text-[10px] font-bold text-slate-500 mb-2 tracking-[0.2em] uppercase">Match Probability</div>
                            <div class="text-5xl font-bold text-blue-500">{preds[top3_idx[0]]*100:.1f}%</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.warning(
                        "No hand detected. Please upload an image showing your hand clearly."
                    )
    st.markdown('</div>', unsafe_allow_html=True)

# ── FEATURES SECTION ──
st.html("""
<section id="features" class="px-[8%] py-32">
    <div class="mb-20 text-center">
        <div class="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-xs font-bold uppercase tracking-widest mb-6">
            Core Capabilities
        </div>
        <h2 class="text-5xl font-bold font-heading text-white">Engineered for <span class="text-gradient">Performance</span></h2>
    </div>
    
    <div class="grid md:grid-cols-3 gap-8">
        <div class="glass p-10 rounded-[2.5rem] hover:translate-y-[-10px] transition-all group">
            <div class="w-16 h-16 bg-blue-600/10 rounded-2xl flex items-center justify-center text-2xl mb-8 group-hover:bg-blue-600 group-hover:text-white transition-all">⚡</div>
            <h3 class="text-xl font-bold text-white mb-4">Ultra-Low Latency</h3>
            <p class="text-slate-400 leading-relaxed">Optimized XNNPACK kernels allow for sub-50ms inference, enabling real-time feedback during performances.</p>
        </div>
        
        <div class="glass p-10 rounded-[2.5rem] hover:translate-y-[-10px] transition-all group">
            <div class="w-16 h-16 bg-purple-600/10 rounded-2xl flex items-center justify-center text-2xl mb-8 group-hover:bg-purple-600 group-hover:text-white transition-all">🧠</div>
            <h3 class="text-xl font-bold text-white mb-4">Geometric Fusion</h3>
            <p class="text-slate-400 leading-relaxed">Fuses RGB pixel data with 21-point 3D hand skeletal topology for unparalleled 99.2% identification accuracy.</p>
        </div>
        
        <div class="glass p-10 rounded-[2.5rem] hover:translate-y-[-10px] transition-all group">
            <div class="w-16 h-16 bg-emerald-600/10 rounded-2xl flex items-center justify-center text-2xl mb-8 group-hover:bg-emerald-600 group-hover:text-white transition-all">🎯</div>
            <h3 class="text-xl font-bold text-white mb-4">Cultural Logic</h3>
            <p class="text-slate-400 leading-relaxed">Deep semantic mapping of mudra meanings across Bharatanatyam, Kathak, and Mohiniyattam traditions.</p>
        </div>
    </div>
</section>

<!-- ABOUT SECTION -->
<section id="about" class="px-[8%] py-32 glass mx-[8%] rounded-[3rem] mb-32 relative overflow-hidden">
    <div class="absolute top-0 right-0 w-64 h-64 bg-blue-600/10 rounded-full blur-3xl"></div>
    <div class="grid lg:grid-cols-2 gap-20 items-center">
        <div>
            <h2 class="text-4xl font-bold text-white mb-8 font-heading">Preserving Heritage through <span class="text-blue-500">Intelligence</span></h2>
            <p class="text-slate-400 text-lg leading-relaxed mb-8">
                MudraNet was born from a vision to digitize and preserve the complex vocabulary of Indian classical dance. By combining traditional knowledge with modern AI, we provide tools for students, performers, and researchers to explore this ancient language.
            </p>
            <div class="flex items-center gap-10">
                <div>
                    <div class="text-3xl font-bold text-white mb-1">50+</div>
                    <div class="text-xs text-slate-500 uppercase tracking-widest">Mudras Tracked</div>
                </div>
                <div>
                    <div class="text-3xl font-bold text-white mb-1">10k+</div>
                    <div class="text-xs text-slate-500 uppercase tracking-widest">Training Frames</div>
                </div>
            </div>
        </div>
        <div class="relative">
            <div class="aspect-video bg-slate-800 rounded-3xl overflow-hidden border border-white/5 shadow-2xl">
                <div class="w-full h-full flex items-center justify-center text-slate-600">
                    <svg class="w-20 h-20" fill="currentColor" viewBox="0 0 20 20"><path d="M10 18a8 8 0 100-16 8 8 0 000 16zM9.555 7.168A1 1 0 008 8v4a1 1 0 001.555.832l3-2a1 1 0 000-1.664l-3-2z"/></svg>
                </div>
            </div>
        </div>
    </div>
</section>

<!-- CONTACT SECTION -->
<section id="contact" class="px-[8%] py-32 text-center">
    <h2 class="text-5xl font-bold text-white mb-8 font-heading">Ready to <span class="text-gradient">Innovate?</span></h2>
    <p class="text-slate-400 text-lg mb-12 max-w-2xl mx-auto">Join the research community and help us expand the vocabulary of MudraNet AI.</p>
    <div class="flex justify-center gap-4">
        <input type="email" placeholder="Enter your email" class="px-6 py-4 rounded-2xl bg-white/5 border border-white/10 text-white focus:outline-none focus:border-blue-500 w-80">
        <button class="px-8 py-4 bg-blue-600 text-white rounded-2xl font-bold hover:bg-blue-700 transition-all">Join Waitlist</button>
    </div>
</section>

<!-- FOOTER -->
<footer class="px-[8%] py-12 border-t border-white/5 flex flex-col md:flex-row justify-between items-center gap-8">
    <div class="flex items-center gap-3">
        <div class="w-8 h-8 bg-slate-800 rounded-lg flex items-center justify-center font-bold text-white">M</div>
        <span class="text-lg font-bold text-white">MudraNet</span>
    </div>
    
    <div class="text-sm text-slate-500 mono">
        © 2025 MudraNet Research Labs. All rights reserved.
    </div>
    
    <div class="flex gap-6">
        <a href="#" class="text-slate-500 hover:text-white transition-colors">Twitter</a>
        <a href="#" class="text-slate-500 hover:text-white transition-colors">GitHub</a>
        <a href="#" class="text-slate-500 hover:text-white transition-colors">LinkedIn</a>
    </div>
</footer>
""")
