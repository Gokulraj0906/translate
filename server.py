"""
Translation server for English -> Indic languages, using AI4Bharat's
IndicTrans2 (MIT licensed). Only loads the en-indic direction, since this
middleware always translates FROM the API's source language (English) TO the
requested language.

Accepts an arbitrary JSON object under "data", walks it, translates every
eligible string leaf, and returns the same structure with those leaves
replaced. Property names matching EXCLUDED_KEY_CONTAINS / PERSON_NAME_KEY_SUFFIXES
(tokens, emails, ids, person names, etc.) are never sent to the model -
translating an access token, email address, or someone's actual name would
corrupt/mangle it.
"""
import os
import re
import time
import json
import logging
import threading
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
    "bn": "ben_Beng", "gu": "guj_Gujr", "kn": "kan_Knda", "ml": "mal_Mlym",
    "mr": "mar_Deva", "or": "ory_Orya", "pa": "pan_Guru", "te": "tel_Telu",
    "ur": "urd_Arab", "as": "asm_Beng",
}

# ---------------------------------------------------------------------------
# Field-name and content exclusions.
# ---------------------------------------------------------------------------
# Longer/specific words - safe to match as a SUBSTRING of the lowercased key,
# since real-world field names containing them are essentially always the
# same kind of data (an id, a token, an email, etc). Low false-positive risk.
EXCLUDED_KEY_SUBSTRING = {
    "guid", "uuid", "sku", "email", "mail", "phone", "mobile", "url", "uri",
    "currency", "iso", "token", "password", "hash", "signature", "path",
    "filename", "extension", "ipaddress", "latitude", "longitude",
    "timestamp", "amount", "price", "total", "percentage", "ratio",
    "colour", "color", "hex", "session",
}

# Short/generic words - matching these as a substring is dangerous, because
# they collide with legitimate translatable field names. "type" alone should
# be excluded, but "roomTypeName" should NOT be (that's exactly the bug this
# split fixes - roomTypeName/paymentType/otaAvilableCount were silently never
# translating because "type"/"no"/"count" matched as substrings inside them).
# These only match when they are the ENTIRE field name.
EXCLUDED_KEY_EXACT = {
    "id", "code", "no", "date", "time", "number", "count", "type", "status",
}

# Person-name fields specifically (a person's actual name should never be
# "translated" - it's not prose, and running it through the model produces
# garbage). Deliberately NOT a blanket "name" substring match - that would
# also catch menuName/hotelName/appName/roomTypeName-style UI labels, which
# ARE meant to be translated. Matched as a suffix against the lowercased key,
# so "guestName", "GuestName", "primaryGuestName" all match "guestname".
PERSON_NAME_KEY_SUFFIXES = {
    "username", "guestname", "customername", "firstname", "lastname",
    "middlename", "fullname", "displayname", "contactname", "employeename",
    "staffname", "ownername", "vendorname", "agentname", "suppliername",
    "drivername", "bookername", "authorname", "createdby", "updatedby",
    "modifiedby", "approvedby", "assignedto",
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
    if key_lower in EXCLUDED_KEY_EXACT:
        return True
    if any(fragment in key_lower for fragment in EXCLUDED_KEY_SUBSTRING):
        return True
    if any(key_lower.endswith(suffix) for suffix in PERSON_NAME_KEY_SUFFIXES):
        return True
    return False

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

# ---------------------------------------------------------------------------
# Translation cache: in-memory dict, protected by a lock (FastAPI's sync def
# endpoints run on a thread pool, so concurrent requests DO race on shared
# state without one), and persisted to disk so it survives container
# restarts instead of starting cold every time.
# ---------------------------------------------------------------------------
CACHE_FILE = Path(os.getenv("CACHE_FILE", "/app/cache/translation_cache.json"))
_MAX_CACHE_ENTRIES = 20000
_cache_lock = threading.Lock()
_translation_cache: Dict[Tuple[str, str], str] = {}


def _cache_key_to_str(key: Tuple[str, str]) -> str:
    target, text = key
    return f"{target}\u241f{text}"  # unit-separator-ish delimiter, unlikely to appear in real text


def _str_to_cache_key(s: str) -> Tuple[str, str]:
    target, _, text = s.partition("\u241f")
    return (target, text)


def load_cache_from_disk() -> None:
    if not CACHE_FILE.exists():
        logger.info(f"No existing cache file at {CACHE_FILE}, starting with an empty cache.")
        return
    try:
        raw = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        with _cache_lock:
            for k, v in raw.items():
                _translation_cache[_str_to_cache_key(k)] = v
        logger.info(f"Loaded {len(_translation_cache)} cached translations from {CACHE_FILE}.")
    except Exception:
        logger.exception(f"Failed to load cache file {CACHE_FILE}, starting with an empty cache.")


def save_cache_to_disk() -> None:
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _cache_lock:
            serializable = {_cache_key_to_str(k): v for k, v in _translation_cache.items()}
        tmp_path = CACHE_FILE.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(serializable, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(CACHE_FILE)  # atomic-ish swap, avoids a half-written cache file on crash
    except Exception:
        logger.exception(f"Failed to save cache file {CACHE_FILE} (non-fatal, continuing).")


load_cache_from_disk()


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

    with _cache_lock:
        for i, text in enumerate(texts):
            cache_key = (target_lang, text)
            cached = _translation_cache.get(cache_key)
            if cached is not None:
                results[i] = cached
            elif text not in distinct_misses:
                distinct_misses[text] = len(miss_texts)
                miss_texts.append(text)

    if miss_texts:
        # Model inference happens OUTSIDE the lock - it's the slow part, and
        # holding a lock across it would serialize every concurrent request
        # through the model unnecessarily (the model call itself is already
        # safe to run concurrently at the Python level for our purposes here).
        translated_misses = translate_batch(miss_texts, target_lang)

        with _cache_lock:
            if len(_translation_cache) > _MAX_CACHE_ENTRIES:
                _translation_cache.clear()
            for text, translated in zip(miss_texts, translated_misses):
                _translation_cache[(target_lang, text)] = translated
            for i, text in enumerate(texts):
                if results[i] is None:
                    results[i] = _translation_cache[(target_lang, text)]

        save_cache_to_disk()  # persist after every batch of new translations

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

@app.post("/cache/invalidate")
def invalidate(target: str | None = None, text: str | None = None):
    with _cache_lock:
        if target and text:
            removed = _translation_cache.pop((target, text), None) is not None
        elif target:
            keys = [k for k in _translation_cache if k[0] == target]
            for k in keys:
                del _translation_cache[k]
            removed = len(keys)
        else:
            removed = len(_translation_cache)
            _translation_cache.clear()
    save_cache_to_disk()
    return {"removed": removed}

@app.get("/health")
def health():
    with _cache_lock:
        cache_size = len(_translation_cache)
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE, "cache_size": cache_size}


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