import csv
import html
import io
import json
import requests
import streamlit as st
import streamlit.components.v1 as components
from urllib.parse import quote

st.set_page_config(
    page_title="VoiceNER | AI Workspace",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:8000/upload-audio"
MAX_UPLOAD_SIZE = 25 * 1024 * 1024  # Must match the FastAPI limit (25 MB)

st.session_state.setdefault("result", None)
st.session_state.setdefault("audio_version", 0)

# ---------------- STYLE ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=Source+Sans+3:wght@400;600;700&display=swap');
.stApp {background:#f4f6fb; color:#171a3a; font-family:'Source Sans 3',sans-serif;}
.block-container {max-width:1120px; padding-top:3.5rem; padding-bottom:3rem;}
[data-testid="stSidebar"] {background:#fff; border-right:1px solid #dfe3f0;}
#MainMenu, footer {visibility:hidden;}
h1,h2,h3 {font-family:'Bricolage Grotesque',sans-serif !important; color:#171a3a !important;}
.stApp p, .stApp label {color:#4b5070;}
.hero {background:#171a3a; border-radius:24px; padding:44px; margin-bottom:28px; display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:36px; align-items:center;}
.hero h1 {color:#fff !important; font-size:clamp(34px,4.5vw,52px); line-height:1.05; margin:0 0 16px; padding:0;}
.stApp .hero p {color:#c9cdea; font-size:18px; margin:0;}
.demo {background:#fff; border-radius:18px; padding:24px;}
.wave {display:flex; align-items:center; gap:4px; height:56px; margin-bottom:16px;}
.wave i {flex:1; background:#4b3fd6; border-radius:4px; animation:pulse 1.6s ease-in-out infinite;}
.wave i:nth-child(3n) {animation-delay:-.5s;}
.wave i:nth-child(4n) {animation-delay:-1s;}
@keyframes pulse {50% {transform:scaleY(.45);}}
@media (prefers-reduced-motion:reduce) {.wave i {animation:none;}}
.stApp .demo p {color:#171a3a; font-size:18px; line-height:2.3;}
.tag {padding:4px 8px; border-radius:7px; font-weight:700; color:#171a3a;}
.tag small {font-size:11px; margin-left:6px; opacity:.7;}
.PER {background:#ffd9e2;} .ORG {background:#d5e4ff;} .LOC {background:#cdf1df;} .MISC {background:#ffe9b8;}
.steps {display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:24px; margin-bottom:12px;}
.step {border-top:3px solid #4b3fd6; padding-top:12px;}
.step b {font-family:'Bricolage Grotesque',sans-serif; font-size:19px;}
.section-title {font-family:'Bricolage Grotesque',sans-serif; font-size:23px; font-weight:800; margin:26px 0 12px;}
.transcript, .metric-card {background:#fff; border:1px solid #dfe3f0; border-radius:16px; padding:22px;}
.transcript {line-height:2.3; font-size:18px;}
.metric-value {font-family:'Bricolage Grotesque',sans-serif; font-size:32px; font-weight:800; color:#4b3fd6;}
.metric-label {font-size:14px; color:#6b7090;}
.stButton button, .stDownloadButton button {border-radius:12px; min-height:46px; font-weight:700;}
.stApp .stButton button[kind="primary"] {background:#4b3fd6; border-color:#4b3fd6;}
.stApp .stButton button[kind="primary"] p {color:#fff;}
</style>
""", unsafe_allow_html=True)

# ---------------- DARK THEME + BACKGROUND IMAGE ----------------
waves = "".join(
    f'<path d="M0 {y} C240 {y-a} 480 {y+a} 720 {y} S1200 {y-a} 1440 {y}" fill="none" stroke="{c}" stroke-width="1.5" opacity=".28"/>'
    for y, a, c in [
        (560, 150, "#7c6cff"),
        (600, 110, "#2dd4bf"),
        (640, 180, "#f472b6"),
        (690, 90, "#7c6cff"),
        (730, 130, "#2dd4bf")
    ]
)
background = quote(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 900">{waves}</svg>'
)

st.markdown(f"""
<style>
.stApp {{background:url("data:image/svg+xml,{background}") center bottom/cover fixed, radial-gradient(circle at 80% 0%, #2a2266, #0b0d1f 60%); color:#eef0ff;}}
[data-testid="stHeader"] {{background:transparent;}}
[data-testid="stSidebar"] {{background:#10132b; border-right:1px solid #272b52;}}
h1,h2,h3,.section-title,.step b {{color:#f4f5ff !important;}}
.stApp p, .stApp label, .metric-label {{color:#b9bde0;}}
.hero, .demo, .transcript, .metric-card {{background:rgba(24,28,62,.78); border:1px solid #33386a;}}
.stApp .demo p, .transcript {{color:#eef0ff;}}
.stApp .tag, .stApp .tag small {{color:#171a3a;}}
.metric-value {{color:#a99dff;}}
.step, .metric-card {{transition:transform .2s, border-color .2s;}}
.step:hover, .metric-card:hover {{transform:translateY(-4px); border-color:#2dd4bf;}}
[data-testid="stFileUploaderDropzone"] {{background:#171a38;}}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🎙️ VoiceNER")
    st.caption("Intelligent speech analysis")
    st.divider()
    page = st.radio(
        "Navigation",
        ["Workspace", "About Project"],
        label_visibility="collapsed"
    )
    st.divider()
    st.markdown("**Built with**")
    st.markdown("Whisper, DistilBERT, FastAPI and Streamlit")


# ---------------- HELPERS ----------------
def entity_kind(label):
    kind = str(label).split("-")[-1].upper()
    kind = {
        "PERSON": "PER",
        "ORGANIZATION": "ORG",
        "LOCATION": "LOC",
        "GPE": "LOC"
    }.get(kind, kind)
    return kind if kind in ("PER", "ORG", "LOC") else "MISC"


def highlight_transcript(text, entities):
    valid = [
        entity for entity in entities
        if isinstance(entity.get("start"), int)
        and isinstance(entity.get("end"), int)
        and 0 <= entity["start"] < entity["end"] <= len(text)
    ]

    result, cursor = [], 0

    for entity in sorted(valid, key=lambda item: item["start"]):
        start, end = entity["start"], entity["end"]

        if start < cursor:
            continue

        label = str(entity.get("label", "ENTITY"))
        result.append(html.escape(text[cursor:start]))
        result.append(
            f'<span class="tag {entity_kind(label)}" '
            f'title="{html.escape(label)}">'
            f'{html.escape(text[start:end])}</span>'
        )
        cursor = end

    result.append(html.escape(text[cursor:]))
    return "".join(result)


def confidence_value(entity):
    try:
        value = float(entity.get("confidence", entity.get("score")))
    except (ValueError, TypeError):
        return None

    return value if 0 <= value <= 1 else None


def section(title):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


def metric_card(column, value, label):
    column.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-label">{label}</div></div>',
        unsafe_allow_html=True
    )


def show_api_error(error):
    """Display FastAPI's detail message when available."""
    try:
        payload = error.response.json()
        message = payload.get("detail", "Audio processing failed.")
    except (ValueError, AttributeError):
        message = "Audio processing failed. Please check the file and try again."

    st.error(f"⚠️ {message}")


# ---------------- WORKSPACE ----------------
if page == "Workspace":
    bars = "".join(
        f'<i style="height:{height}%"></i>'
        for height in [
            25, 45, 70, 40, 90, 60, 30, 75, 100, 55, 35,
            65, 85, 50, 28, 72, 48, 92, 38, 58, 26, 44
        ]
    )

    st.markdown(f"""
<div class="hero">
<div>
<h1>Speak. See who, where and what.</h1>
<p>Record or upload audio. VoiceNER writes out your words and picks out the names, organisations and places.</p>
</div>
<div class="demo">
<div class="wave" aria-hidden="true">{bars}</div>
<p><span class="tag PER">Priya<small>Person</small></span> joined <span class="tag ORG">Infosys<small>Organisation</small></span> in <span class="tag LOC">Bengaluru<small>Location</small></span>.</p>
</div>
</div>
<div class="steps">
<div class="step"><b>1. Add audio</b><p>Use your microphone or upload a file.</p></div>
<div class="step"><b>2. Analyze it</b><p>Whisper transcribes, DistilBERT finds entities.</p></div>
<div class="step"><b>3. Read the results</b><p>A highlighted transcript with confidence scores.</p></div>
</div>
""", unsafe_allow_html=True)

    # Interactive decorative waveform
    components.html("""
<canvas id="c" style="width:100%;height:130px;display:block;cursor:crosshair"></canvas>
<script>
const c = document.getElementById("c"), g = c.getContext("2d");
let mx = -999, boost = 0, t = 0;
c.onpointermove = e => mx = e.offsetX;
c.onpointerleave = () => mx = -999;
c.onpointerdown = () => boost = 1;
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
function draw() {
  const w = c.width = c.clientWidth, h = c.height = 130;
  for (let x = 4; x < w; x += 10) {
    const near = Math.max(0, 1 - Math.abs(x - mx) / 120);
    const v = 10 + 22 * Math.abs(Math.sin(x / 47 + t) * Math.sin(x / 113 - t / 2)) + 70 * near + 45 * boost;
    g.fillStyle = `hsl(${245 - 75 * near} 90% 70%)`;
    g.fillRect(x, (h - v) / 2, 5, v);
  }
  if (!still) t += 0.04;
  boost *= 0.93;
  requestAnimationFrame(draw);
}
draw();
</script>
""", height=140)

    section("Add your audio")
    record_tab, upload_tab = st.tabs(
        ["🎙️ Record voice", "📁 Upload audio"]
    )

    audio = None

    with record_tab:
        recorded = st.audio_input(
            "Record with your microphone",
            key=f"record_{st.session_state.audio_version}"
        )
        if recorded is not None:
            audio = recorded

    with upload_tab:
        uploaded = st.file_uploader(
            "Choose an audio file (WAV, FLAC or OGG)",
            type=["wav", "flac", "ogg"],
            key=f"upload_{st.session_state.audio_version}"
        )
        if uploaded is not None:
            audio = uploaded

    if audio is not None:
        section("Preview")
        st.audio(audio)

        col1, col2 = st.columns([3, 1])
        process = col1.button(
            "Analyze audio",
            type="primary",
            use_container_width=True
        )

        if col2.button("Clear audio", use_container_width=True):
            st.session_state.result = None
            st.session_state.audio_version += 1
            st.rerun()

        if process:
            audio_bytes = audio.getvalue()

            if not audio_bytes:
                st.error("The selected recording is empty. Please record or upload audio again.")

            elif len(audio_bytes) > MAX_UPLOAD_SIZE:
                st.error("This audio file exceeds the 25 MB upload limit. Please choose a smaller file.")

            else:
                # Clear old results so they are not mistaken for this upload's results.
                st.session_state.result = None

                filename = getattr(audio, "name", None) or "recording.wav"
                content_type = (
                    getattr(audio, "type", None) or "application/octet-stream"
                )

                with st.spinner(
                    "Transcribing your audio and finding entities..."
                ):
                    try:
                        response = requests.post(
                            API_URL,
                            files={
                                "file": (
                                    filename,
                                    audio_bytes,
                                    content_type
                                )
                            },
                            timeout=180
                        )
                        response.raise_for_status()

                        result_data = response.json()

                        if not isinstance(result_data, dict):
                            st.error("The backend returned an unexpected response.")
                        else:
                            st.session_state.result = result_data

                    except requests.exceptions.HTTPError as error:
                        show_api_error(error)

                    except requests.exceptions.ConnectionError:
                        st.error(
                            "Cannot connect to FastAPI. Please start your backend first."
                        )

                    except requests.exceptions.Timeout:
                        st.error(
                            "Request timed out. Try a shorter recording or check whether the backend is still processing."
                        )

                    except requests.exceptions.RequestException as error:
                        st.error(f"Network error while contacting the API: {error}")

                    except (ValueError, json.JSONDecodeError):
                        st.error("The backend returned invalid JSON.")

    # ---------------- RESULTS ----------------
    data = st.session_state.result

    if data:
        transcription = data.get(
            "transcription",
            data.get("transcript", "")
        )
        entities = data.get("entities", [])
        entities = entities if isinstance(entities, list) else []

        scores = [
            score for score in map(confidence_value, entities)
            if score is not None
        ]

        section("Overview")
        m1, m2, m3 = st.columns(3)

        metric_card(m1, len(entities), "Entities detected")
        metric_card(
            m2,
            len({entity.get("label", "") for entity in entities}),
            "Entity categories"
        )
        metric_card(
            m3,
            f"{sum(scores) / len(scores):.1%}" if scores else "N/A",
            "Average confidence"
        )

        section("Transcript")
        if transcription:
            st.markdown(
                f'<div class="transcript">'
                f'{highlight_transcript(transcription, entities)}'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.info("No transcription was returned.")

        section("Extracted entities")
        if not entities:
            st.info("No entities detected.")

        for entity in entities:
            score = confidence_value(entity)
            label = str(entity.get("label", "ENTITY"))

            with st.container(border=True):
                left, right = st.columns([3, 1])

                left.markdown(
                    f'<span class="tag {entity_kind(label)}">'
                    f'{html.escape(str(entity.get("text", "Unknown")))}'
                    f'<small>{html.escape(label)}</small></span>',
                    unsafe_allow_html=True
                )

                if score is None:
                    right.caption("Confidence unavailable")
                else:
                    right.metric("Confidence", f"{score:.2%}")
                    st.progress(score)

        # ---------------- DOWNLOAD RESULTS ----------------
        section("Download your results")

        # JSON contains the complete API response.
        json_data = json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        )

        # CSV contains one row per entity.
        csv_buffer = io.StringIO()
        csv_fields = [
            "filename",
            "transcription",
            "entity_text",
            "entity_label",
            "start",
            "end",
            "confidence"
        ]

        writer = csv.DictWriter(
            csv_buffer,
            fieldnames=csv_fields
        )
        writer.writeheader()

        for entity in entities:
            writer.writerow({
                "filename": data.get("filename", ""),
                "transcription": transcription,
                "entity_text": entity.get("text", ""),
                "entity_label": entity.get("label", ""),
                "start": entity.get("start", ""),
                "end": entity.get("end", ""),
                "confidence": confidence_value(entity)
            })

        download_col1, download_col2 = st.columns(2)

        with download_col1:
            st.download_button(
                label="📄 Download JSON",
                data=json_data,
                file_name="voice_ner_results.json",
                mime="application/json",
                use_container_width=True
            )

        with download_col2:
            st.download_button(
                label="📊 Download CSV",
                data=csv_buffer.getvalue(),
                file_name="voice_ner_results.csv",
                mime="text/csv",
                use_container_width=True
            )

        with st.expander("View complete API response"):
            st.json(data)


# ---------------- ABOUT ----------------
else:
    st.markdown("""
<div class="hero">
<div>
<h1>About VoiceNER</h1>
<p>A voice-based Named Entity Recognition system powered by speech recognition and transformer models.</p>
</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
### Technology stack
| Component | Technology |
|---|---|
| Speech recognition | OpenAI Whisper |
| Named entity recognition | Fine-tuned DistilBERT |
| Backend API | FastAPI |
| Frontend | Streamlit |
| Deep learning | PyTorch |
| NLP framework | Hugging Face Transformers |

### How it works
1. You record speech through the browser.
2. Streamlit sends the audio to FastAPI.
3. Whisper converts the audio into text.
4. DistilBERT identifies entities in the transcript.
5. The API returns labels, character positions and confidence scores.
6. Streamlit displays the results.

### Project objective
To build an integrated speech and NLP application that automatically extracts structured information from spoken language.
""")
