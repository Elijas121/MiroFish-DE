"""
Run one idea seed through the full MiroFish pipeline via the local API
(ontology -> graph -> agents -> simulation -> report) and save the report
as Markdown.

Usage (from backend/, with `npm run dev` running):
    uv run python scripts/run_idea.py ideen/app-blocker.md
    uv run python scripts/run_idea.py ideen/*.md --runden 36
"""

import argparse
import os
import sys
import time
from datetime import datetime

import requests

API = os.environ.get("MIROFISH_API", "http://localhost:5001")
DEFAULT_OUT = os.environ.get("MIROFISH_REPORT_DIR", "berichte")
DEFAULT_QUESTION = (
    "Wie reagieren die beteiligten Personen auf diese Geschäftsidee? "
    "Welche Einwände, Ängste und Gründe zum Kaufen oder Ablehnen nennen sie? "
    "Welche Fragen sollte das Gründerteam echten Zielkunden im Gespräch stellen?"
)


def post(path, **kwargs):
    r = requests.post(f"{API}{path}", timeout=600, **kwargs)
    r.raise_for_status()
    body = r.json()
    if not body.get("success", False):
        raise RuntimeError(f"{path}: {body.get('error')}")
    return body["data"]


def get(path):
    r = requests.get(f"{API}{path}", timeout=60)
    r.raise_for_status()
    return r.json()["data"]


def wait(label, poll, done, interval=10, timeout=3600):
    start = time.time()
    last = None
    while time.time() - start < timeout:
        state = poll()
        status, msg = done(state)
        if msg != last:
            print(f"  [{label}] {msg}")
            last = msg
        if status == "ok":
            return state
        if status == "failed":
            raise RuntimeError(f"{label} fehlgeschlagen: {msg}")
        time.sleep(interval)
    raise TimeoutError(f"{label}: Zeitlimit überschritten")


def run(seed_path, question, rounds, out_dir):
    name = os.path.splitext(os.path.basename(seed_path))[0]
    print(f"\n=== {name} ===")

    with open(seed_path, "rb") as f:
        onto = post("/api/graph/ontology/generate",
                    files={"files": (os.path.basename(seed_path), f, "text/markdown")},
                    data={"project_name": name, "simulation_requirement": question})
    project_id = onto["project_id"]
    print(f"  Ontologie: {len(onto['ontology'].get('entity_types', []))} Typen")

    task = post("/api/graph/build", json={"project_id": project_id})["task_id"]
    wait("Graph", lambda: get(f"/api/graph/task/{task}"),
         lambda d: ("ok" if d["status"] == "completed" else "failed" if d["status"] == "failed" else "run",
                    d.get("error") or d.get("message", "")))

    sim_id = post("/api/simulation/create", json={"project_id": project_id})["simulation_id"]
    prep = post("/api/simulation/prepare", json={"simulation_id": sim_id})
    print(f"  Agenten-Typen: {', '.join(prep.get('entity_types', []))}")
    if prep.get("task_id"):
        wait("Agenten", lambda: post("/api/simulation/prepare/status",
                                     json={"task_id": prep["task_id"], "simulation_id": sim_id}),
             lambda d: ("ok" if d.get("status") in ("completed", "ready") else
                        "failed" if d.get("status") == "failed" else "run", d.get("message", "")))

    post("/api/simulation/start", json={"simulation_id": sim_id, "platform": "parallel",
                                       "max_rounds": rounds, "force": True})
    wait("Simulation", lambda: get(f"/api/simulation/{sim_id}/run-status"),
         lambda d: ("ok" if d.get("twitter_completed") and d.get("reddit_completed") else
                    "failed" if d.get("runner_status") == "failed" else "run",
                    d.get("error") or f"Runde {d.get('current_round')}/{rounds}, "
                                      f"{d.get('total_actions_count')} Aktionen"), interval=15)

    rep = post("/api/report/generate", json={"simulation_id": sim_id, "force_regenerate": True})
    wait("Bericht", lambda: post("/api/report/generate/status", json={"task_id": rep["task_id"]}),
         lambda d: ("ok" if d.get("status") == "completed" else
                    "failed" if d.get("status") == "failed" else "run",
                    d.get("error") or d.get("message", "")), interval=15)

    report = get(f"/api/report/{rep['report_id']}")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d")
    out = os.path.join(out_dir, f"{stamp} {name}.md")
    header = (f"> MiroFish-Simulation · Seed: `{os.path.basename(seed_path)}` · {rounds} Runden · "
              f"Simulation `{sim_id}` · Bericht `{rep['report_id']}`\n"
              f"> ⚠️ Simulierte KI-Personen, keine Marktforschung. Ersetzt keine echten Gespräche.\n\n")
    with open(out, "w", encoding="utf-8") as f:
        f.write(header + (report.get("markdown_content") or ""))
    print(f"  ✅ Bericht: {out}")
    return out


def main():
    p = argparse.ArgumentParser(description="Ideen-Seed komplett durch MiroFish laufen lassen")
    p.add_argument("seeds", nargs="+", help="Markdown-Datei(en) mit der Ideenbeschreibung")
    p.add_argument("--frage", default=DEFAULT_QUESTION, help="Simulationsanforderung")
    p.add_argument("--runden", type=int, default=24, help="Runden = simulierte Stunden ab 0 Uhr (min. 24)")
    p.add_argument("--out", default=DEFAULT_OUT, help="Zielordner für die Berichte")
    a = p.parse_args()

    try:
        requests.get(f"{API}/health", timeout=5).raise_for_status()
    except Exception:
        sys.exit(f"Backend unter {API} nicht erreichbar. Erst `npm run dev` im Projektordner starten.")

    failed = []
    for seed in a.seeds:
        try:
            run(seed, a.frage, max(a.runden, 24), a.out)
        except Exception as e:  # keep going with the remaining seeds
            print(f"  ❌ {seed}: {e}")
            failed.append(seed)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
