"""
Smoke test for the local setup: verifies the LLM endpoint (plain + JSON mode)
and the Zep API key without starting a simulation.

Usage (from backend/):  uv run python scripts/check_setup.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.config import Config  # noqa: E402
from app.utils.llm_client import LLMClient  # noqa: E402


def mask(value):
    return f"{value[:4]}…" if value else "(leer)"


def check_llm():
    cfg = Config.get_llm_config()
    print(f"LLM: {cfg['base_url']} · Modell {cfg['model']} · Key {mask(cfg['api_key'])}")
    client = LLMClient()
    text = client.chat([{"role": "user", "content": "Antworte nur mit: OK"}], max_tokens=10)
    print(f"  Chat: {text!r}")
    data = client.chat_json([
        {"role": "system", "content": "Antworte ausschließlich als JSON-Objekt."},
        {"role": "user", "content": 'Gib {"status": "ok"} als JSON zurück.'},
    ], max_tokens=50)
    print(f"  JSON-Modus: {data}")


def check_zep():
    from zep_cloud.client import Zep

    print(f"Zep: Key {mask(Config.ZEP_API_KEY)}")
    client = Zep(api_key=Config.ZEP_API_KEY)
    graphs = client.graph.list_all(page_size=1)
    print(f"  Verbindung ok ({type(graphs).__name__})")


def main():
    failed = False
    for name, fn in (("LLM", check_llm), ("Zep", check_zep)):
        try:
            fn()
            print(f"✅ {name} funktioniert\n")
        except Exception as e:  # report every failure, keep checking the rest
            failed = True
            print(f"❌ {name} fehlgeschlagen: {e}\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
