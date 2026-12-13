"""Shared configuration: paths, Neo4j driver, Gemini client."""
import os
import ssl
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_DIR = DATA / "raw" / "stw"
PAGES_FILE = DATA / "pages.jsonl"
EXTRACT_DIR = DATA / "extracted"
MANIFEST = DATA / "manifest.json"

load_dotenv(ROOT / ".env")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBED_MODEL = "BAAI/bge-base-en-v1.5"  # local, see embed.py
EMBED_DIM = 768


def neo4j_driver():
    """Neo4j driver that trusts the Windows/OS certificate store.

    Needed on machines where antivirus/proxy software re-signs TLS traffic,
    which makes the default certifi bundle reject Aura's certificate.
    """
    from neo4j import GraphDatabase

    uri = os.environ["NEO4J_URI"]
    auth = (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"])
    try:
        import truststore

        ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        # ssl_context can only be combined with the plain scheme
        uri = uri.replace("neo4j+s://", "neo4j://").replace("bolt+s://", "bolt://")
        return GraphDatabase.driver(uri, auth=auth, ssl_context=ctx, notifications_min_severity="OFF")
    except ImportError:
        return GraphDatabase.driver(uri, auth=auth, notifications_min_severity="OFF")


def neo4j_database() -> str | None:
    return os.getenv("NEO4J_DATABASE") or None


def gemini_client():
    from google import genai
    from google.genai import types

    # explicit timeout: without one a stalled request can block forever
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                        http_options=types.HttpOptions(timeout=90_000))


def read_jsonl(path) -> list[dict]:
    """Split on '\\n' only: str.splitlines() would also break on U+2028, form feeds, etc.
    that occur inside PDF text strings."""
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


# ---------------------------------------------------------------- resilient generation
# Free-tier quotas are per model, so when one model is rate-limited (HTTP 429) we fall
# through to the next one instead of failing; only if every model is busy do we wait.
ANSWER_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_ANSWER_MODELS",
    "gemini-2.5-flash,gemini-3.5-flash,gemini-3.1-flash-lite,gemini-2.5-flash-lite,gemini-3.5-flash-lite",
).split(",") if m.strip()]

_gen_client = None
_gen_lock = __import__("threading").Lock()


class DailyQuotaExhausted(RuntimeError):
    """Every model in the chain has used up its free-tier requests for today."""


_exhausted_today: set[str] = set()


def generate(contents, models: list[str] | None = None, max_rounds: int = 4, **config_kwargs):
    """generate_content with a model fallback chain and 429-aware waiting. Returns the response.

    * per-minute 429 -> try the next model; if all are busy, wait for the suggested retry delay
    * per-day 429    -> mark that model exhausted for this process and never call it again
    """
    import random
    import re
    import time

    from google.genai import types

    global _gen_client
    with _gen_lock:  # threads must share ONE client; a replaced client is garbage-collected and closes
        if _gen_client is None:
            _gen_client = gemini_client()
    models = models or ANSWER_MODELS
    last = None
    for rnd in range(max_rounds):
        wait = 10.0
        live = [m for m in models if m not in _exhausted_today]
        if not live:
            raise DailyQuotaExhausted(f"daily free-tier quota used up for: {', '.join(models)}")
        for m in live:
            kw = dict(config_kwargs)
            if not m.startswith("gemini-2.5"):
                kw.pop("thinking_config", None)  # newer models manage thinking themselves
            try:
                return _gen_client.models.generate_content(model=m, contents=contents,
                                                           config=types.GenerateContentConfig(**kw))
            except Exception as e:
                last, msg = e, str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    if "PerDay" in msg:
                        _exhausted_today.add(m)
                    elif (d := re.search(r"retry in ([\d.]+)s", msg)):
                        wait = min(wait if rnd else float(d.group(1)), float(d.group(1)))
                    continue
                if any(c in msg.lower() for c in ("500", "503", "unavailable", "internal", "404", "not_found", "timed out",
                                                    "timeout", "deadline")):
                    continue
                raise
        if all(m in _exhausted_today for m in models):
            raise DailyQuotaExhausted(f"daily free-tier quota used up for: {', '.join(models)}")
        time.sleep(wait + random.uniform(0.5, 2))
    raise last
