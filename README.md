# 🎬 FictionCast

**Automated Audiobook Video Generator** — Convert fiction ebooks into cinematic, AI-illustrated audiobook videos with a multi-panel comic-book visual style.

```
PDF / EPUB / TXT
     ↓
AI Scene Detection  (GPT-4o)
     ↓
AI Narration Audio  (OpenAI TTS)
     ↓
AI Comic Panel Prompts  (GPT-4o — differentiated per-panel sub-text)
     ↓
AI Illustrations  (DALL-E 3 — portrait/landscape sized per panel shape)
     ↓
Multi-Panel Stitching  (Pillow — manga/comic layouts)
     ↓
Pan-and-Scan Video  (FFmpeg — camera sweeps across panels)
     ↓
Final MP4
```

---

## ✨ Features

| Feature | Detail |
|---|---|
| 📚 Input formats | PDF, EPUB, plain TXT |
| 🎭 Scene splitting | GPT-4o with fine / medium / coarse granularity |
| 🔊 AI narration | OpenAI TTS (`tts-1-hd`) — 6 voice choices |
| 🖼️ Comic layouts | 11 dynamic manga/comic multi-panel layouts |
| 🎨 Art styles | Dark fantasy, watercolour, manga, film noir, etc. |
| 👁️ Visual continuity | Character bible, landmark & item registries |
| 🖥️ Review UI | Gradio browser UI — edit prompts, regenerate panels, approve |
| 🎬 Video assembly | FFmpeg pan-and-scan camera synced to narration word count |
| 💸 Mock mode | Full pipeline with zero API cost for testing |

---

## 🚀 Quick Start

### 1. Clone & set up environment

```powershell
git clone https://github.com/<your-username>/fictioncast.git
cd fictioncast
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure API key

```powershell
copy .env.example .env
# Edit .env — paste your OpenAI API key
```

### 3. Run in mock mode (zero cost — great for testing)

```powershell
python -m fictioncast run sample_story.txt
```

Mock mode is **on by default** — every AI call is simulated locally so you can walk through the complete pipeline without spending anything.

### 4. Run with real AI (live mode)

```powershell
python -m fictioncast run "my_novel.epub" --no-mock
```

---

## 📖 Usage

```powershell
# Full pipeline
python -m fictioncast run "book.pdf"

# Run only stages 5 and 6 (prompts + images)
python -m fictioncast run "book.pdf" --stage 5-6

# Force mock mode
python -m fictioncast run "book.pdf" --mock

# Force live mode (reads OPENAI_API_KEY from .env)
python -m fictioncast run "book.pdf" --no-mock

# Show project status
python -m fictioncast info "projects/my_novel"

# List all projects
python -m fictioncast list
```

---

## 🗂️ Project Output Structure

Each book processed gets its own folder inside `projects/`:

```
projects/my_novel/
├── project.json          ← Metadata, pipeline state, cost tracking
├── source/               ← Original ebook (copied for reproducibility)
├── stage_1_ingest/       ← Raw extracted text
├── stage_2_parse/        ← Cleaned & structured JSON
├── stage_3_scenes/       ← AI-detected scenes (location, mood, characters…)
├── stage_4_tts/          ← Narration audio files (.mp3)
├── stage_5_prompts/      ← Panel prompts per scene (JSON)
├── stage_6_images/       ← Generated panel images + stitched composites
├── approved/             ← User-approved images (copied from stage_6)
├── stage_7_temp/         ← Per-scene MP4 segments
├── output/               ← Final assembled video
└── logs/                 ← Run logs and cost summary
```

---

## ⚙️ Configuration

Edit `config.yaml` at the project root to customise the pipeline:

```yaml
mock_mode: true            # Set to false for live API calls

llm:
  model: gpt-4o
  temperature: 0.3
  scene_granularity: medium   # fine | medium | coarse

tts:
  model: tts-1-hd
  voice: onyx               # alloy | echo | fable | onyx | nova | shimmer

image:
  style_profile: "cinematic, dramatic lighting, highly detailed, 4K"
  layout_generation_mode: stitched   # stitched (recommended) | single_prompt

# Visual continuity registries — keep characters / landmarks consistent
characters:
  "Character Name":
    description: "detailed physical description for DALL-E"

landmarks:
  "Place Name":
    description: "detailed visual description"

items:
  "Key Item":
    description: "visual description"
```

---

## 🎨 Comic Panel Layouts

FictionCast dynamically selects one of **11 manga/comic layouts** based on the scene narrative. Layouts range from simple 2-panel vertical splits to complex 4-panel asymmetric grids:

| Layout key | Panels | Description |
|---|---|---|
| `vertical_2` | 2 | Side-by-side, equal columns |
| `horizontal_2_uneven_top` | 2 | Wide top strip + tall bottom |
| `horizontal_2_uneven_bottom` | 2 | Tall top + wide bottom strip |
| `vertical_3` | 3 | Three equal columns |
| `split_v_h2` | 3 | Left column + right split into 2 rows |
| `split_h2_v` | 3 | Left split into 2 rows + right column |
| `split_h_v2` | 3 | Top strip + two bottom columns |
| `horizontal_3_uneven` | 3 | Three uneven horizontal strips |
| `split_v_h3` | 4 | Left + right split into 3 rows |
| `split_h_v3` | 4 | Top strip + three bottom columns |
| `split_v2_h2` | 4 | Two columns each split into uneven rows |

---

## 💰 Estimated API Costs (Live Mode)

| Book size | Scenes | GPT-4o | TTS HD | DALL-E 3 | Total |
|---|---|---|---|---|---|
| Short story (~10 pages) | 4–8 | ~$0.02 | ~$0.05 | ~$0.32–$0.64 | **~$0.40–$0.70** |
| Novella (50–100 pages) | 20–50 | ~$0.15–$0.70 | ~$0.45–$0.90 | ~$1.60–$4.00 | **~$2–$6** |
| Novel (300–500 pages) | 80–200 | ~$1.50–$6.00 | ~$2.70–$4.50 | ~$6.40–$16 | **~$10–$26** |

*DALL-E 3 cost: $0.04/image standard, $0.08/image HD. Two panels per scene assumed.*

---

## 🧪 Running Tests

```powershell
# Layout registry + stitching + FFmpeg pan expression tests
python test_dynamic_layouts.py

# UI function smoke tests
python test_ui_functions.py
```

---

## 🛠️ Pipeline Stages

| # | Stage | What it does |
|---|---|---|
| 1 | Ingest | Extracts raw text from PDF/EPUB/TXT |
| 2 | Parse | Detects chapters, cleans text, builds structured JSON |
| 3 | Scene Split | GPT-4o splits chapters into scenes with metadata |
| 4 | TTS | Generates narration audio per scene |
| 5 | Prompts | GPT-4o writes differentiated panel prompts for each scene |
| 6 | Images | DALL-E 3 generates panels; Gradio UI for review & approval |
| 7 | Video | FFmpeg assembles pan-and-scan video segments → final MP4 |

---

## 📄 License

Personal / educational use only.
