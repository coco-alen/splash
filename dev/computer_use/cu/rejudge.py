"""Judge a run's file tasks again from the sandboxes it archived:
python -m cu.rejudge RUN_NAME [TASK ...]

For when a judge could not read the outcome at the time, as when an app's
automation prompt was still waiting for an answer. Each task's archived
sandbox is copied back to ~/cu-sandbox and its judge run again; the run's
results.jsonl is rewritten with the new verdicts (the old one is kept as
results.before-rejudge.jsonl). Web tasks, whose state lived in the browser,
cannot be judged again.
"""

import json
import os
import shutil
import sys

from . import realweb, suite
from .server import RUNS


def main(name: str, only: list[str]) -> None:
    os.environ["CU_IWORK_JUDGE"] = "1"
    run = RUNS / name
    lines = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines()
             if line.strip()]
    changed = 0
    for r in lines:
        if r.get("kind") != "task" or (only and r["id"] not in only):
            continue
        if not only and not r.get("unjudged"):
            continue
        task = suite.SUITE_BY_ID.get(r["id"]) or realweb.REAL_BY_ID.get(r["id"])
        archived = run / r["id"] / "sandbox"
        if task is None or task.browser or not archived.is_dir():
            print(f"{r['id']}: cannot judge again (web task or no archive)")
            continue
        suite.quit_apps()
        if suite.SANDBOX.exists():
            shutil.rmtree(suite.SANDBOX)
        shutil.copytree(archived, suite.SANDBOX)
        try:
            success, why = task.judge(None)
            r.update(success=success, why=why, unjudged=False, rejudged=True)
        except Exception as error:
            r.update(why=f"judge error: {error}", unjudged=True)
        print(f"{r['id']}: {'DONE' if r['success'] else 'FAILED'} ({r['why']})")
        changed += 1
    if changed:
        shutil.copy(run / "results.jsonl", run / "results.before-rejudge.jsonl")
        (run / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                                   for r in lines))
    suite.quit_apps()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
