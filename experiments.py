"""Сборка experiments.csv по фактическим ответам dev, длинам и таймерам."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from common import read_rows, sha
from prepare import verified
from score import score


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build(predictions, runs=None):
    dev = verified("dev")
    rows = []
    for name in ("base", "dpo", "grpo", "dpo_beta05"):
        file = predictions / f"dev_answers_{name}.jsonl"
        if runs is None:
            meta = load(Path("evidence") / file.with_suffix(".meta.json").name)
            done = Path("evidence") / f"{name}_done.json"
        else:
            meta = load(file.with_suffix(".meta.json"))
            done = runs / name / "done.json"
        if sha(file) != meta["sha256"] or [r["id"] for r in meta["lengths"]] != [q["id"] for q in dev]:
            raise ValueError(f"Длины и предсказания не согласованы для {file}")
        res = score(read_rows(file), dev)
        if any(res[k] for k in ("extra_ids", "missing", "duplicates", "field_mismatch")):
            raise ValueError(f"Некорректный JSONL {file}")
        info = {} if name == "base" else load(done)
        rows.append(dict(name=name, method=info.get("method", "base"),
                         generations=info.get("generations", 0),
                         train_minutes=round(info["seconds"] / 60, 1) if info else 0,
                         dev_accuracy=round(res["accuracy"], 6),
                         mean_answer_tokens=round(mean(x["tokens"] for x in meta["lengths"]), 2)))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=Path("."))
    p.add_argument("--runs", type=Path, help="Для нового обучения, иначе используются журналы evidence/")
    p.add_argument("--output", type=Path, default=Path("checks/experiments.csv"))
    args = p.parse_args()
    table = build(args.predictions, args.runs)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(args.output.read_text(), end="")
