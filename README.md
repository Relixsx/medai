---
title: MedAI Breast Cancer Platform
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# MedAI — Backend API

FastAPI backend for the MedAI dual-modality breast-cancer platform:

- **Histopathology** — DenseNet-121 fine-tuned on PCam (~88.0% accuracy, 87.5% sensitivity)
- **Mammography** — ensemble of 3× EfficientNet-B4 on RSNA (patient-level AUC 0.8443)
- **Shared** — Grad-CAM heatmaps, audience-aware explanations, Groq-powered chat assistant

**Research / educational use only — not a medical device and not a substitute for professional diagnosis.**

## Key endpoints
- `GET /health`
- `POST /predict`, `POST /explain/visual` — histopathology
- `POST /mammogram/predict`, `POST /mammogram/visual` — mammography
- `POST /chat/stream` — streaming chat (Groq)

## Configuration
Set these as **Space secrets** (Settings → Variables and secrets):
- `GROQ_API_KEY` — required for the chat assistant
- `CHAT_MODEL` *(optional)* — defaults to `openai/gpt-oss-120b`
- `USE_LLM_MODEL` *(optional)* — leave `false` to use the lightweight template explainer
