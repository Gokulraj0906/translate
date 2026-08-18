"""
Translation server for English -> Indic languages, using AI4Bharat's
IndicTrans2 (MIT licensed). Only loads the en-indic direction, since this
middleware always translates FROM the API's source language (English) TO the
requested language.

Accepts an arbitrary JSON object under "data", walks it, translates every
eligible string leaf, and returns the same structure with those leaves
replaced. Property names matching EXCLUDED_KEY_CONTAINS (tokens, emails,
ids, etc.) are never sent to the model - translating an access token or
email address would corrupt it and break the client's next request.
"""
import os
import re
import time
import logging
from typing import Any, Dict, List, Tuple
from pathlib import Path
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor  # pinned via requirements.txt - see note there

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("indic-translate-server")


def load_env_file(env_path: str = ".env") -> None:
    path = Path(env_path)
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


load_env_file()

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN not found. Please set it in the .env file.")
logger.info("HF_TOKEN loaded successfully.")

MODEL_NAME = os.getenv("MODEL_NAME", "ai4bharat/indictrans2-en-indic-dist-200M")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Simple ISO 639-1 codes (what the .NET middleware sends) -> FLORES-200 codes
# (what IndicTrans2 expects). Extend this as you enable more languages.
LANG_CODE_MAP = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "ta": "tam_Taml",
    # "bn": "ben_Beng", "gu": "guj_Gujr", "kn": "kan_Knda", "ml": "mal_Mlym",
    # "mr": "mar_Deva", "or": "ory_Orya", "pa": "pan_Guru", "te": "tel_Telu",
    # "ur": "urd_Arab", "as": "asm_Beng",
}

# ---------------------------------------------------------------------------
# Field-name and content exclusions.
# ---------------------------------------------------------------------------
EXCLUDED_KEY_CONTAINS = {
    "id", "guid", "uuid", "code", "sku", "email", "mail", "phone", "mobile",
    "url", "uri", "currency", "iso", "token", "password", "hash",
    "signature", "path", "filename", "extension", "ipaddress", "latitude",
    "longitude", "date", "time", "timestamp", "number", "no", "count",
    "amount", "price", "total", "percentage", "ratio", "color", "colour",
    "hex", "type", "status", "session",
}

MIN_TRANSLATABLE_LENGTH = 2
_GUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_NUMERIC_RE = re.compile(r"^[+-]?\d+(\.\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?(\.\d+)?(Z|[+-]\d{2}:?\d{2})?)?$")


def is_key_excluded(key: str | None) -> bool:
    if key is None:
        return False
    key_lower = key.lower()
    return any(fragment in key_lower for fragment in EXCLUDED_KEY_CONTAINS)


def is_translatable(key: str | None, text: str) -> bool:
    if len(text.strip()) < MIN_TRANSLATABLE_LENGTH:
        return False
    if is_key_excluded(key):
        return False
    if _GUID_RE.match(text):
        return False
    if _EMAIL_RE.match(text):
        return False
    if _URL_RE.match(text):
        return False
    if _NUMERIC_RE.match(text):
        return False
    if _DATE_RE.match(text):
        return False
    if len(text) > 60 and " " not in text:
        return False
    return True


app = FastAPI(title="indic-translate-server")

logger.info(f"Loading {MODEL_NAME} on {DEVICE} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, token=HF_TOKEN)
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME, trust_remote_code=True, token=HF_TOKEN, torch_dtype=torch.float32,
).to(DEVICE)
model.eval()
ip = IndicProcessor(inference=True)
logger.info("Model loaded, ready to serve.")

_translation_cache: Dict[Tuple[str, str], str] = {}
_MAX_CACHE_ENTRIES = 20000


class TranslateRequest(BaseModel):
    target: str
    data: Any


class TranslateResponse(BaseModel):
    translatedText: Any


@app.get("/languages")
def languages():
    return [{"code": code} for code in LANG_CODE_MAP.keys()]


def translate_batch(texts: List[str], target_lang: str) -> List[str]:
    if not texts:
        return []

    tgt_lang = LANG_CODE_MAP[target_lang]
    src_lang = LANG_CODE_MAP["en"]

    batch = ip.preprocess_batch(texts, src_lang=src_lang, tgt_lang=tgt_lang)
    inputs = tokenizer(
        batch, truncation=True, padding="longest", return_tensors="pt", return_attention_mask=True,
    ).to(DEVICE)

    with torch.no_grad():
        generated = model.generate(**inputs, use_cache=True, min_length=0, max_length=256, num_beams=1)

    with tokenizer.as_target_tokenizer():
        decoded = tokenizer.batch_decode(
            generated.detach().cpu().tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=True,
        )

    return ip.postprocess_batch(decoded, lang=tgt_lang)


def translate_with_cache(texts: List[str], target_lang: str) -> List[str]:
    results: List[str | None] = [None] * len(texts)
    distinct_misses: Dict[str, int] = {}
    miss_texts: List[str] = []

    for i, text in enumerate(texts):
        cache_key = (target_lang, text)
        cached = _translation_cache.get(cache_key)
        if cached is not None:
            results[i] = cached
        elif text not in distinct_misses:
            distinct_misses[text] = len(miss_texts)
            miss_texts.append(text)

    if miss_texts:
        translated_misses = translate_batch(miss_texts, target_lang)

        if len(_translation_cache) > _MAX_CACHE_ENTRIES:
            _translation_cache.clear()

        for text, translated in zip(miss_texts, translated_misses):
            _translation_cache[(target_lang, text)] = translated

        for i, text in enumerate(texts):
            if results[i] is None:
                results[i] = _translation_cache[(target_lang, text)]

    return [r if r is not None else "" for r in results]


def collect(obj: Any, key: str | None, texts: List[str]) -> Any:
    if isinstance(obj, str):
        if is_translatable(key, obj):
            texts.append(obj)
            return {"__translate_idx__": len(texts) - 1}
        return obj
    elif isinstance(obj, dict):
        return {k: collect(v, k, texts) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [collect(v, key, texts) for v in obj]
    else:
        return obj


def apply_translations(obj: Any, translations: List[str]) -> Any:
    if isinstance(obj, dict):
        if set(obj.keys()) == {"__translate_idx__"}:
            return translations[obj["__translate_idx__"]]
        return {k: apply_translations(v, translations) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [apply_translations(v, translations) for v in obj]
    else:
        return obj


@app.post("/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest):
    if req.target not in LANG_CODE_MAP:
        raise HTTPException(status_code=400, detail=f"Unsupported language: {req.target}")

    texts: List[str] = []
    marked = collect(req.data, None, texts)

    if not texts:
        return TranslateResponse(translatedText=req.data)

    start = time.perf_counter()
    logger.info(f"Translating {len(texts)} text fragments to {req.target}")

    try:
        translations = translate_with_cache(texts, req.target)
        translated_json = apply_translations(marked, translations)
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(f"Translated {len(texts)} fragments to {req.target} in {elapsed_ms:.0f}ms")
        return TranslateResponse(translatedText=translated_json)
    except Exception as ex:
        logger.exception("Translation failed")
        raise HTTPException(status_code=500, detail=str(ex))


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE, "cache_size": len(_translation_cache)}


@app.get("/selftest")
def selftest():
    """
    Sanity check with a known input/expected-shape output, independent of
    any client. If this doesn't come back in Devanagari script, the model
    pipeline itself is broken - not your .NET code, not curl escaping.
    """
    sample = "Your reservation has been confirmed"
    hi = translate_batch([sample], "hi")[0]
    ta = translate_batch([sample], "ta")[0]
    is_devanagari = any("\u0900" <= ch <= "\u097F" for ch in hi)
    is_tamil = any("\u0B80" <= ch <= "\u0BFF" for ch in ta)
    return {
        "input": sample,
        "hi_output": hi,
        "hi_looks_correct_script": is_devanagari,
        "ta_output": ta,
        "ta_looks_correct_script": is_tamil,
    }