"""Merge desktop runs into one table: python -m cu.report [RUN_NAME_SUBSTRING ...]

Runs are grouped by a column name: the model's short name and the run's label,
with labels joined by --group (e.g. v3-ground+v3b -> v3). For each task the
latest result in the group wins.
"""

import json
import sys

from .server import RUNS, load_run

LEVELS = {}


def collect(patterns: list[str], groups: dict[str, str]) -> dict[str, dict[str, dict]]:
    columns: dict[str, dict[str, dict]] = {}
    for run in sorted(RUNS.glob("*_desktop_*")):
        if patterns and not any(p in run.name for p in patterns):
            continue
        meta, results = load_run(run.name)
        model = meta.get("model", "").split("/")[-1].split("-GGUF")[0]
        label = run.name.split("_desktop_", 1)[1]
        column = f"{model} {groups.get(label, label)}"
        for r in results:
            if r.get("kind") != "task":
                continue
            LEVELS[r["id"]] = r["level"]
            columns.setdefault(column, {})[r["id"]] = r
    return columns


def table(columns: dict[str, dict[str, dict]]) -> str:
    names = list(columns)
    tasks = sorted({t for c in columns.values() for t in c}, key=lambda t: (LEVELS[t], t))
    out = ["| Task | L | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for task in tasks:
        cells = []
        for name in names:
            r = columns[name].get(task)
            if r is None:
                cells.append("")
            else:
                mark = "✅" if r["success"] else "❌"
                cells.append(f"{mark} {r['steps']} st, {r.get('wall', 0):.0f}s")
        out.append(f"| {task} | {LEVELS[task]} | " + " | ".join(cells) + " |")
    totals = []
    for name in names:
        rs = list(columns[name].values())
        done = sum(r["success"] for r in rs)
        calls = [s for r in rs for s in r.get("seconds", [])]
        mean = sum(calls) / len(calls) if calls else 0
        totals.append(f"**{done}/{len(rs)}**, {mean:.1f} s/step")
    out.append("| **Total** | | " + " | ".join(totals) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    args = sys.argv[1:]
    groups = {}
    if "--group" in args:
        i = args.index("--group")
        for spec in args[i + 1].split(","):
            members, _, name = spec.partition("=")
            for m in members.split("+"):
                groups[m] = name
        del args[i:i + 2]
    print(table(collect(args, groups)))
    if "--json" in args:
        print(json.dumps(collect(args, groups), default=str)[:200])
