# 🛡️ BorderGuard AI — Multi-Model Border Surveillance & Tactical C2 Platform

> **Note on Deployment:** This repository documents the original, full-featured implementation of the project, available at [Border Security Project](https://border-security-project.vercel.app/). Due to its large dependency footprint (approximately 5 GB), the original implementation exceeds the resource limits of the available hosting environment.
>
> To ensure accessibility and provide a functional live demo, a lightweight version has been developed and deployed on Streamlit: [BorderGuard AI — Streamlit Demo](https://bordergaurd-ai.streamlit.app/).
>
> **Important:** This README describes the original implementation and its architecture, features, and functionality. The Streamlit deployment is an optimized, lightweight adaptation and may differ in implementation and feature availability.

BorderGuard AI is an end-to-end aerial, satellite, and ground-perimeter threat detection and Command & Control (C2) system. It fuses a **5-model Ultralytics YOLO ensemble** (including Oriented Bounding Box and dedicated military asset weights) with **ByteTrack + Kalman kinematic tracking**, **Haversine geospatial geofencing**, a **6-factor probabilistic threat scoring engine**, **LLM tactical brief generation**, and a **tamper-evident SHA-256 cryptographic audit chain**.

---

## ✨ Key Capabilities

1. **5-Model YOLO Ensemble (`backend/app/detector.py`)**
   - **`visdronebest.pt`** — UAV/drone perspective detector optimized for small ground targets (`pedestrian`, `people`, `car`, `van`, `truck`, `bus`, `motor`).
   - **`xviewbest.pt`** — Overhead satellite detector trained across 60 classes (`Tank`, `Armored Personnel Carrier`, `Military Aircraft`, `Helicopter`, `Maritime Vessel`, `Engineering Vehicle`, etc.).
   - **`yolo26n-obb.pt`** — Oriented Bounding Box (OBB) detector (DOTA 15-class format) outputting 4-corner rotated polygons for angled aircraft, ships, bridges, harbors, and vehicles.
   - **`defencebest.pt`** — Dedicated defense asset detector for `Combat tank`, `Missile`, `Military aircraft`, `Military truck`, `Warship`, and `Soldier`.
   - **`border_yolo.pt`** — Custom perimeter security detector trained on `armored_vehicle`, `military_vehicle`, `missile`, `plane`, `ship`, `soldier`, `tank`, and `weapon`.
   - **Cross-Model Shapely NMS (`_apply_ensemble_nms`)** — Deduplicates overlapping horizontal and oriented polygon predictions across models using exact geometric Intersection-over-Union ($\text{IoU} > 0.45$).

2. **6-Factor Probabilistic Threat Scoring (`backend/app/scoring_engine.py`)**
   $$\mathcal{S} = 0.45\mathcal{L} + 0.25\mathcal{P} + 0.15\mathcal{V} + 0.05\mathcal{D} + 0.05\rho + 0.05\mathcal{E}$$
   - **$\mathcal{L}$ (Lethality — 45%)**: Confidence-modulated class lethality prior ($0.98$ for missiles, $0.95$ for combat tanks, $0.90$ for warships/military aircraft, $0.85$ for armored/military vehicles, $0.75$ for soldiers).
   - **$\mathcal{P}$ (Spatial Proximity — 25%)**: Class-conditional exponential border decay $\exp(-\lambda \cdot d_{\text{km}})$.
   - **$\mathcal{V}$ (Kinematics — 15%)**: Kalman-filtered radial closing velocity toward the border perimeter.
   - **$\mathcal{D}$ (Dwell Time — 5%)**: Temporal persistence of tracked targets across frames.
   - **$\rho$ (Crowd/Convoy Density — 5%)**: Multi-object formation multiplier.
   - **$\mathcal{E}$ (Environmental Concealment — 5%)**: Weather, low-visibility, nocturnal, and terrain modifiers.

3. **Tamper-Evident SHA-256 Audit Chain (`backend/app/audit_chain.py`)**
   - Every login, registration, detection analysis, operator feedback, and deletion is chained via `SHA-256(id | timestamp | user_id | action | detail | prev_hash)`.
   - Live integrity verification via `GET /api/audit/verify-chain` and `GET /api/readyz`.

4. **Tactical C2 Frontend (`frontend/`)**
   - Interactive Leaflet GIS radar map (`pages/dashboard.html`) with live 5-model selector, confidence presets (`0.10`, `0.25`, `0.60`), single-image / batch / video / frame-sequence upload, PDF dossier export, and AI tactical assistant.

---

## 📁 Cleaned Project Structure

```text
border-surveillance/
├── README.md                        # Project overview, setup, and API reference
├── .gitignore                       # Git ignore rules
├── data/
│   └── demo_samples/                # 5 sample UAV/satellite test images
├── docs/
│   └── ARCHITECTURE.md              # Detailed system architecture & mathematical specs
├── backend/
│   ├── .env.example                 # Backend environment template
│   ├── requirements.txt             # Pinned Python dependencies
│   ├── pytest.ini                   # Pytest configuration
│   ├── run.py                       # Uvicorn server entrypoint (:8000)
│   ├── smoke_test.py                # End-to-end backend smoke test
│   ├── models/                      # 5 YOLO neural network weights (.pt)
│   │   ├── border_yolo.pt
│   │   ├── defencebest.pt
│   │   ├── visdronebest.pt
│   │   ├── xviewbest.pt
│   │   └── yolo26n-obb.pt
│   ├── data/
│   │   ├── assets/                  # GeoJSON border polygons & sector coordinates
│   │   └── images/detections/       # Runtime local image storage
│   ├── app/
│   │   ├── main.py                  # FastAPI app, middleware, health/readiness probes
│   │   ├── config.py                # Environment settings (Pydantic BaseSettings)
│   │   ├── database.py              # SQLite WAL engine, ORM models, default seeding
│   │   ├── auth.py                  # JWT Bearer + HttpOnly cookies + CSRF guard
│   │   ├── audit_chain.py           # SHA-256 cryptographic hash chain & verifier
│   │   ├── detector.py              # 5-model YOLO router + Shapely OBB/HBB NMS
│   │   ├── detection_pipeline.py    # 7-step synchronous detection pipeline
│   │   ├── tracker.py               # ByteTrack + 2D Kalman filter tracker pool
│   │   ├── scoring_engine.py        # 6-factor probabilistic threat scoring engine
│   │   ├── border_intel.py          # Haversine distance & GeoJSON zone classifier
│   │   ├── fusion.py                # Weather, visibility, terrain & night fusion
│   │   ├── threat_assessor.py       # LLM (Groq) + deterministic tactical brief engine
│   │   ├── chatbot.py               # Tactical C2 AI chat assistant
│   │   ├── logger.py                # Structured JSON & console request-ID logger
│   │   ├── utils.py                 # Geometric IoU and Haversine utilities
│   │   ├── routes/
│   │   │   ├── auth_routes.py       # /api/auth/* (login, register, refresh, logout, me)
│   │   │   ├── detection_routes.py  # /api/detections/* (analyze, video, sequence, pdf)
│   │   │   ├── audit_routes.py      # /api/audit/* (logs, my-logs, verify-chain, sitrep)
│   │   │   └── chat_routes.py       # /api/chat/* (message, status)
│   │   └── services/
│   │       ├── detection_service.py # Detection detail & risk-factor reconstruction
│   │       ├── intel_service.py     # Automated SITREP & 24h threat summary
│   │       └── pdf_service.py       # ReportLab PDF tactical dossier generator
│   └── tests/
│       └── unit/                    # Unit test suite (auth, border_intel, fusion, scoring)
└── frontend/
    ├── package.json                 # Vite dev/build scripts
    ├── vite.config.js               # Vite server (:3001) + /api & /images proxy to :8000
    ├── index.html                   # Landing page & authentication modal
    ├── css/                         # Design system & tactical HUD stylesheets
    ├── js/                          # Frontend controllers & services
    │   ├── auth.js                  # Session, token refresh, and CSRF header manager
    │   ├── config.js                # Runtime configuration
    │   ├── dashboard.js             # Main C2 radar controller
    │   ├── main.js                  # Landing page controller
    │   ├── utils.js                 # API client, caching, XSS escaping, toasts
    │   └── services/
    │       ├── BatchController.js   # Bounded 3-worker concurrent batch uploader
    │       ├── ChatController.js    # Tactical chat drawer controller
    │       ├── HealthMonitor.js     # Live /api/health status poller
    │       └── MapService.js        # Leaflet GIS map & polygon overlay service
    ├── pages/                       # Application & technical reference pages
    │   ├── dashboard.html           # Live C2 Radar & multi-model analysis console
    │   ├── diagnostics.html         # Live subsystem & 5-model registry health matrix
    │   ├── architecture.html        # System architecture diagrams
    │   ├── documentation.html       # Interactive REST API reference
    │   ├── guide.html               # Operator field guide
    │   ├── detections.html          # Detection analytics overview
    │   ├── overview.html            # Platform overview
    │   ├── hardware.html            # Edge hardware specifications
    │   └── telemetry.html           # Sensor mesh telemetry specifications
    └── public/examples/             # Landing page showcase mockups
```

---

## 🚀 Quickstart Guide

### 1. Start the FastAPI Backend (`:8000`)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Copy default environment configuration
cp .env.example .env

# Launch the backend server on http://localhost:8000
python3 run.py
```

On first startup, `init_db()` automatically initializes SQLite in **WAL mode**, seeds the Genesis SHA-256 audit block, and provisions the default administrator account:
- **Username:** `commander`
- **Password:** `BorderGuard#2026`

### 2. Start the Frontend Dev Server (`:3001`)

```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:3001`** in your browser. Vite automatically proxies `/api/*` and `/images/*` requests to `http://127.0.0.1:8000`.

### 3. Run Verification & Unit Tests

```bash
cd backend
python3 smoke_test.py
pytest
```

---

## 🔌 Core API Routing Reference

| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/healthz` | Public | Lightweight container liveness probe |
| `GET` | `/api/readyz` | Public | Readiness probe verifying DB connectivity + SHA-256 audit chain integrity |
| `GET` | `/api/health` | Public | Detailed subsystem status & 5-model weight registry (`visdrone`, `xview`, `obb`, `defencebest`, `border_yolo`) |
| `POST` | `/api/auth/login` | Public | Authenticate user and set JWT Bearer + `HttpOnly` cookies |
| `POST` | `/api/auth/register` | Public | Register a new operator account |
| `POST` | `/api/detections/analyze` | Bearer/Cookie | Run 5-model ensemble inference, tracking, fusion, scoring & LLM brief on base64 image |
| `POST` | `/api/detections/analyze_video` | Bearer/Cookie | Frame-sampled multi-model video tracking and threat assessment |
| `POST` | `/api/detections/analyze_sequence` | Bearer/Cookie | Frame-sequence multi-model tracking and threat assessment |
| `GET` | `/api/detections/history` | Bearer/Cookie | Paginated detection history (`category` & `batch_id` filters supported) |
| `GET` | `/api/detections/{id}/pdf` | Bearer/Cookie | Download ReportLab tactical dossier PDF |
| `GET` | `/api/audit/verify-chain` | Bearer/Cookie | Verify full SHA-256 cryptographic audit trail |
| `GET` | `/api/audit/logs` | Admin | Retrieve full tamper-evident audit chain |
| `GET` | `/api/audit/my-logs` | Bearer/Cookie | Retrieve current operator's audit trail |
| `GET` | `/api/audit/threat-summary` | Bearer/Cookie | 24-hour aggregated threat & zone crossing telemetry |

---

## Non-Commercial & Privacy Notice

This is a free, non-commercial educational/portfolio project provided **as-is** under the MIT License. No third-party analytics, ad pixels, or tracking SDKs are included. For privacy, data-erasure (India DPDP), or copyright/takedown requests, please open an issue on this repository or refer to `SECURITY.md`.
