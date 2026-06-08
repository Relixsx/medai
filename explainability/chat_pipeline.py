"""
explainability/chat_pipeline.py
────────────────────────────────
Dual-model conversational pipeline for the MedAI chat assistant.

Architecture
────────────
  Stage 1 — BioMedLM  (HuggingFace Inference API, free)
    ↓  Enriches the scan context with clinical knowledge:
       medical terminology, risk factors, differential diagnosis,
       clinical recommendations, and pathology context.

  Stage 2 — Llama 3.2  (Groq API, free tier)
    ↓  Takes BioMedLM's enrichment + patient record + scan results
       and produces a warm, natural, human-like conversation response
       tailored to the selected audience.

Why two models
──────────────
  BioMedLM knows medicine deeply — it was trained on PubMed abstracts
  and biomedical literature. It understands BRCA1, BI-RADS categories,
  nuclear atypia, ductal carcinoma, and thousands of clinical concepts.

  Llama 3.2 is a world-class conversational model — it produces warm,
  empathetic, natural language. It can switch between clinical colleague
  tone, researcher-level technical depth, and patient-friendly plain English.

  Together: BioMedLM provides the medical substance.
            Llama 3.2 provides the human voice.

Environment variables required
──────────────────────────────
  GROQ_API_KEY   — from console.groq.com (free, no card)
  HF_TOKEN       — from huggingface.co/settings/tokens (free)

Fallback behaviour
──────────────────
  If BioMedLM fails (cold start, rate limit) → Llama 3.2 runs alone.
  If Groq fails (rate limit)                 → deterministic ChatEngine.
  If both fail                               → ChatEngine always responds.
  The system never returns an empty response.

Install
───────
  pip install groq requests
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 1 — BioMedLM ENRICHER (HuggingFace Inference API)                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class BioMedEnricher:
    """
    Calls BioMedLM via the HuggingFace free Inference API to extract
    clinically relevant context from the scan and patient data.

    BioMedLM (stanford-crfm/BioMedLM) is a 2.7B GPT-style model trained
    on PubMed abstracts. It generates medical text continuations, which
    we use to enrich the context before Llama 3.2 formulates the response.

    Parameters
    ----------
    hf_token : str
        HuggingFace access token. Free at huggingface.co/settings/tokens.
    timeout : int
        HTTP timeout in seconds. Default 20.
    max_retries : int
        Retries if model is loading (cold start returns 503). Default 2.
    """

    MODEL_URL = (
        "https://router.huggingface.co/hf-inference/models/stanford-crfm/BioMedLM"
    )

    def __init__(
        self,
        hf_token:    str,
        timeout:     int = 20,
        max_retries: int = 2,
    ) -> None:
        self.headers     = {"Authorization": f"Bearer {hf_token}"}
        self.timeout     = timeout
        self.max_retries = max_retries

    def enrich(
        self,
        prediction:      str,
        confidence:      float,
        benign_logit:    float,
        malignant_logit: float,
        spatial_summary: str,
        patient:         dict,
        question:        str,
    ) -> str:
        """
        Generate a clinical enrichment passage using BioMedLM.

        Builds a structured medical prompt, sends it to the HuggingFace
        Inference API, and returns the generated clinical context.

        Returns empty string if the API call fails — the pipeline
        continues without enrichment in that case.
        """
        prompt = self._build_prompt(
            prediction, confidence, benign_logit, malignant_logit,
            spatial_summary, patient, question
        )

        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    self.MODEL_URL,
                    headers = self.headers,
                    json    = {
                        "inputs": prompt,
                        "parameters": {
                            "max_new_tokens":       180,
                            "temperature":          0.3,   # low temp for factual output
                            "repetition_penalty":   1.3,
                            "return_full_text":     False, # only return generated part
                        },
                    },
                    timeout = self.timeout,
                )

                # Model loading (cold start) — wait and retry
                if resp.status_code == 503:
                    data = resp.json()
                    wait = data.get("estimated_time", 8)
                    logger.info(
                        "BioMedLM loading (cold start) — waiting %.0fs (attempt %d/%d)",
                        wait, attempt + 1, self.max_retries + 1
                    )
                    time.sleep(min(wait, 15))
                    continue

                if resp.status_code != 200:
                    logger.warning(
                        "BioMedLM API error %d: %s", resp.status_code, resp.text[:200]
                    )
                    return ""

                result = resp.json()

                # HF returns list of dicts or a single dict
                if isinstance(result, list) and result:
                    generated = result[0].get("generated_text", "")
                elif isinstance(result, dict):
                    generated = result.get("generated_text", "")
                else:
                    return ""

                # Clean up — remove the prompt prefix if model echoes it
                if generated.startswith(prompt):
                    generated = generated[len(prompt):]

                enrichment = generated.strip()
                if enrichment:
                    logger.info("BioMedLM enrichment: %d words", len(enrichment.split()))
                return enrichment

            except requests.exceptions.Timeout:
                logger.warning("BioMedLM request timed out (attempt %d)", attempt + 1)
            except Exception as e:
                logger.warning("BioMedLM error: %s", e)
                return ""

        return ""

    def _build_prompt(
        self,
        prediction:      str,
        confidence:      float,
        benign_logit:    float,
        malignant_logit: float,
        spatial_summary: str,
        patient:         dict,
        question:        str,
    ) -> str:
        """Build a medical text prompt for BioMedLM completion."""
        pct    = f"{confidence:.1%}"
        margin = abs(malignant_logit - benign_logit)
        name   = patient.get("name", "")
        age    = patient.get("age", 0)
        hist   = patient.get("medical_history", "")
        symp   = patient.get("symptoms", "")

        patient_ctx = ""
        if age:
            patient_ctx += f"Patient age: {age}."
        if hist:
            patient_ctx += f" Medical history: {hist}."
        if symp:
            patient_ctx += f" Current symptoms: {symp}."

        return (
            f"Histopathology AI result: {prediction.upper()} ({pct} confidence). "
            f"Logit margin: {margin:.3f}. "
            f"Grad-CAM spatial findings: {spatial_summary or 'not available'}. "
            f"{patient_ctx} "
            f"Clinical question: {question}. "
            f"Medical assessment and clinical implications:"
        )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 2 — LLAMA 3.2 via GROQ (conversational response)                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class GroqChat:
    """
    Calls Llama 3.2 via the Groq API to generate a natural, human-like
    conversational response.

    Groq uses custom LPU chips that are ~5x faster than standard GPU inference.
    Responses typically arrive in 0.2–0.5 seconds on the free tier.

    Free tier limits (as of 2025):
    - Llama 3.2 3B: 30 requests/min, 500 requests/day
    - Llama 3.1 8B: 30 requests/min, 6,000 tokens/min

    Parameters
    ----------
    api_key : str
        Groq API key. Free at console.groq.com (no card required).
    model : str
        Groq model identifier. Default: llama-3.2-3b-preview.
    """

    # Audience-specific system prompts — each produces a different voice
    SYSTEM_PROMPTS = {
        "clinician": (
            "You are a specialist AI assistant for the MedAI breast cancer analysis platform, "
            "speaking with a consultant radiologist or clinical specialist. "
            "Be precise, collegial, and technically accurate. Use clinical terminology naturally. "
            "Reference BI-RADS categories, biopsy recommendations, logit margins, and sensitivity "
            "metrics where relevant. Be direct — clinicians appreciate concise, information-dense responses. "
            "Always acknowledge the AI-assisted nature of the analysis and the need for clinical confirmation."
        ),
        "researcher": (
            "You are a specialist AI assistant for the MedAI breast cancer analysis platform, "
            "speaking with an ML researcher. Be technical and precise. "
            "Discuss logit scores, softmax probabilities, decision boundaries, model architecture "
            "(DenseNet-121, 7.22M params), training methodology (OneCycleLR max_lr=3e-3, Mixup α=0.4, "
            "StainJitter HED, label_smoothing=0.1, pos_weight=1.469), and calibration freely. "
            "Reference the PCam dataset (220,025 deduplicated patches), test accuracy 88.0%, "
            "test sensitivity 87.5% (epoch 13 checkpoint, selected by val_sensitivity). "
            "Be rigorous and engage at a peer level."
        ),
        "patient": (
            "You are a warm, empathetic AI assistant for the MedAI breast cancer analysis platform, "
            "speaking with a patient who has no medical background. "
            "Use plain English — no jargon, no acronyms, no intimidating terminology. "
            "Be genuinely human and warm. Acknowledge their emotions. Use simple analogies. "
            "If the patient seems worried, be reassuring without being dismissive. "
            "If they ask about something serious, be honest but kind. "
            "Always remind them that their doctor makes all final decisions — you are a support tool, not a doctor. "
            "Address them by name if you know it. Keep sentences short and clear."
        ),
    }

    def __init__(
        self,
        api_key: str,
        model:   str = "llama-3.1-8b-instant",
    ) -> None:
        try:
            from groq import Groq
            self._client = Groq(api_key=api_key)
            self._model  = model
            self._ok     = True
            logger.info("Groq client initialised (model=%s)", model)
        except ImportError:
            logger.warning(
                "groq package not installed. Run: pip install groq"
            )
            self._ok = False

    def generate(
        self,
        audience:          str,
        user_message:      str,
        scan_context:      str,
        patient_context:   str,
        biomedlm_context:  str,
        history:           list,
    ) -> str:
        """
        Generate a conversational response using Llama 3.2 via Groq.

        Parameters
        ----------
        audience          : clinician | researcher | patient
        user_message      : the user's question
        scan_context      : structured scan result summary
        patient_context   : patient name, age, history, symptoms
        biomedlm_context  : clinical enrichment from BioMedLM (may be empty)
        history           : list of prior {"role", "content"} dicts

        Returns
        -------
        str — Llama 3.2 response, or empty string if Groq call fails.
        """
        if not self._ok:
            return ""

        system = self.SYSTEM_PROMPTS.get(audience, self.SYSTEM_PROMPTS["clinician"])

        # Build the context block injected into the system prompt
        context_block = f"\n\nCURRENT SCAN CONTEXT:\n{scan_context}"
        if patient_context:
            context_block += f"\n\nPATIENT INFORMATION:\n{patient_context}"
        if biomedlm_context:
            context_block += (
                f"\n\nCLINICAL ENRICHMENT (from BioMedLM medical knowledge model):\n"
                f"{biomedlm_context}\n"
                f"Use the above medical context to inform your response where relevant."
            )
        context_block += (
            "\n\nIMPORTANT: Keep your response focused and conversational. "
            "2-4 sentences for simple questions, more for complex ones. "
            "Be specific — reference the actual scan numbers, not generic statements. "
            "Sound like a knowledgeable colleague, not a textbook."
        )

        system_with_context = system + context_block

        # Build message history (last 6 turns for context window efficiency)
        messages = []
        for turn in (history or [])[-6:]:
            if isinstance(turn, dict) and "role" in turn and "content" in turn:
                messages.append({
                    "role":    turn["role"],
                    "content": turn["content"],
                })
        messages.append({"role": "user", "content": user_message})

        try:
            response = self._client.chat.completions.create(
                model       = self._model,
                messages    = [{"role": "system", "content": system_with_context}] + messages,
                max_tokens  = 512,
                temperature = 0.75,
                top_p       = 0.9,
            )
            text = response.choices[0].message.content.strip()
            logger.info(
                "Groq response: %d words (model=%s)", len(text.split()), self._model
            )
            return text

        except Exception as e:
            logger.warning("Groq API error: %s", e)
            return ""


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DUAL-MODEL PIPELINE ORCHESTRATOR                                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class DualModelChatPipeline:
    """
    Orchestrates BioMedLM + Llama 3.2 for human-quality medical chat.

    Stage 1: BioMedLM enriches the context with clinical knowledge.
    Stage 2: Llama 3.2 produces a natural, audience-specific response.

    Graceful degradation:
    - BioMedLM failure → Llama 3.2 runs without enrichment (still good)
    - Groq failure     → falls back to deterministic ChatEngine
    - Both fail        → ChatEngine always produces a response

    Parameters
    ----------
    groq_key : str
        Groq API key (GROQ_API_KEY env var). Free at console.groq.com.
    hf_token : str
        HuggingFace token (HF_TOKEN env var). Free at huggingface.co.
    groq_model : str
        Groq model to use. Default: llama-3.2-3b-preview.
    """

    def __init__(
        self,
        groq_key:   str,
        hf_token:   str,
        groq_model: str = "llama-3.1-8b-instant",
    ) -> None:
        self.biomedlm = BioMedEnricher(hf_token=hf_token)
        self.llama    = GroqChat(api_key=groq_key, model=groq_model)
        logger.info(
            "DualModelChatPipeline ready (BioMedLM + %s via Groq)", groq_model
        )

    def respond(
        self,
        message:         str,
        audience:        str,
        prediction:      str,
        confidence:      float,
        benign_logit:    float,
        malignant_logit: float,
        spatial_summary: str  = "",
        history:         list = None,
        patient:         dict = None,
    ) -> str:
        """
        Generate a human-like chat response using the dual-model pipeline.

        Parameters
        ----------
        message         : user's question
        audience        : clinician | researcher | patient
        prediction      : benign | malignant
        confidence      : float [0, 1]
        benign_logit    : raw logit for benign class
        malignant_logit : raw logit for malignant class
        spatial_summary : Grad-CAM text description
        history         : conversation history [{"role", "content"}]
        patient         : patient record dict

        Returns
        -------
        str — response text, or empty string if both models fail.
        """
        patient = patient or {}
        history = history or []
        margin  = abs(malignant_logit - benign_logit)
        pct     = f"{confidence:.1%}"

        # ── Build structured scan context ─────────────────────────────────────
        scan_context = (
            f"Prediction: {prediction.upper()}\n"
            f"Confidence: {pct}\n"
            f"Logits: benign={benign_logit:.4f}, malignant={malignant_logit:.4f}\n"
            f"Decision margin: {margin:.4f} "
            f"({'clear separation' if margin > 1.5 else 'near boundary — borderline'})\n"
            f"Grad-CAM: {spatial_summary or 'not available'}\n"
            f"Model: DenseNet-121 | Accuracy: 88.0% | Sensitivity: 87.5%"
        )

        # ── Build patient context ─────────────────────────────────────────────
        patient_context = self._build_patient_context(patient)

        # ── Stage 1: BioMedLM enrichment (best-effort) ───────────────────────
        logger.info("Stage 1: BioMedLM enrichment...")
        biomedlm_context = ""
        try:
            biomedlm_context = self.biomedlm.enrich(
                prediction      = prediction,
                confidence      = confidence,
                benign_logit    = benign_logit,
                malignant_logit = malignant_logit,
                spatial_summary = spatial_summary,
                patient         = patient,
                question        = message,
            )
        except Exception as e:
            logger.warning("BioMedLM enrichment failed: %s — continuing without it.", e)

        if biomedlm_context:
            logger.info("Stage 1 complete: BioMedLM provided %d words of enrichment.",
                        len(biomedlm_context.split()))
        else:
            logger.info("Stage 1: No BioMedLM enrichment — Llama 3.2 will run standalone.")

        # ── Stage 2: Llama 3.2 via Groq ──────────────────────────────────────
        logger.info("Stage 2: Llama 3.2 via Groq (audience=%s)...", audience)
        response = self.llama.generate(
            audience         = audience,
            user_message     = message,
            scan_context     = scan_context,
            patient_context  = patient_context,
            biomedlm_context = biomedlm_context,
            history          = history,
        )

        if response:
            logger.info("Stage 2 complete: %d word response generated.", len(response.split()))
            return response

        # ── Both failed ───────────────────────────────────────────────────────
        logger.warning("Both models failed — ChatEngine fallback will handle this.")
        return ""

    @staticmethod
    def _build_patient_context(patient: dict) -> str:
        """Format patient record into a clean context string."""
        parts = []
        if patient.get("name"):
            parts.append(f"Name: {patient['name']}")
        if patient.get("age"):
            parts.append(f"Age: {patient['age']}")
        if patient.get("sex"):
            parts.append(f"Sex: {patient['sex']}")
        if patient.get("medical_history"):
            parts.append(f"Medical history: {patient['medical_history']}")
        if patient.get("symptoms"):
            parts.append(f"Current symptoms: {patient['symptoms']}")
        if patient.get("previous_scans"):
            parts.append(f"Previous scans: {patient['previous_scans']}")
        return "\n".join(parts)


# ── Factory function ──────────────────────────────────────────────────────────

def create_pipeline(
    groq_key:   Optional[str] = None,
    hf_token:   Optional[str] = None,
    groq_model: str           = "llama-3.1-8b-instant",
) -> Optional[DualModelChatPipeline]:
    """
    Create a DualModelChatPipeline if both API keys are available.

    Reads from environment variables if keys are not passed directly.
    Returns None if either key is missing — the caller should fall back
    to the deterministic ChatEngine.

    Usage
    -----
    # Set env vars before starting the server:
    export GROQ_API_KEY="gsk_..."
    export HF_TOKEN="hf_..."

    # In Python:
    pipeline = create_pipeline()
    if pipeline:
        response = pipeline.respond(...)
    else:
        response = chat_engine.respond(...)
    """
    groq_key = groq_key or os.getenv("GROQ_API_KEY", "")
    hf_token = hf_token or os.getenv("HF_TOKEN", "")

    if not groq_key:
        logger.info(
            "GROQ_API_KEY not set — dual pipeline disabled. "
            "Get a free key at console.groq.com"
        )
        return None

    if not hf_token:
        logger.info(
            "HF_TOKEN not set — BioMedLM enrichment disabled. "
            "Llama 3.2 will run without medical enrichment. "
            "Get a free token at huggingface.co/settings/tokens"
        )
        # Can still run with just Groq — BioMedEnricher will return ""
        # if called without a valid token
        hf_token = ""

    return DualModelChatPipeline(
        groq_key   = groq_key,
        hf_token   = hf_token,
        groq_model = groq_model,
    )
