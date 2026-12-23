"""Парный анализ. Для воспроизведения сводных чисел достаточно counts.json из выполненного запуска."""
import argparse
from pathlib import Path
import json
import numpy as np
from common import read_rows
from score import score, compare, mcnemar_p

PAIRS = (("dpo","base"), ("grpo","base"), ("dpo","grpo"), ("dpo_beta05","dpo"))


def estimate(w, l, n=300):
    samples = np.random.default_rng(2604).multinomial(n, [w/n, l/n, (n-w-l)/n], size=100_000)
    lo, hi = np.percentile(100*(samples[:,0]-samples[:,1])/n, [2.5, 97.5])
    return {"won": w, "lost": l, "pp": 100*(w-l)/n, "interval": [float(lo), float(hi)], "p": mcnemar_p(w,l)}


def corrected(contrasts):
    floor = 0.0
    for i, d in enumerate(sorted(contrasts.values(), key=lambda x:x["p"])):
        floor = max(floor, min(1.0, d["p"]*(len(contrasts)-i)))
        d["holm"] = floor
    return contrasts


def from_dev(folder):
    refs = read_rows("data/dev.jsonl")
    preds = {}
    stats = {}
    for model in ("base","dpo","grpo","dpo_beta05"):
        path = Path(folder) / f"dev_answers_{model}.jsonl"
        if path.exists():
            preds[model] = read_rows(path)
            stats[model] = score(preds[model], refs)
            if any(stats[model][k] for k in ("extra_ids","missing","duplicates","field_mismatch")):
                raise ValueError(f"{path} содержит расхождения с dev")
    contrasts = {}
    for a,b in PAIRS:
        if a not in stats or b not in stats:
            continue
        result = compare(stats[a],stats[b])
        info = estimate(result["only_new"], result["only_base"], len(refs))
        for label, winner, loser in (("won_missing", a, b), ("lost_missing", b, a)):
            info[label] = sum(stats[winner]["correct"][r["id"]] and r["answer"] is None for r in preds[loser])
        contrasts[f"{a}-{b}"] = info
    return corrected(contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev-dir", help="Каталог с полными ответами dev для пересчёта по ID")
    opts = p.parse_args()
    if opts.dev_dir:
        results = from_dev(opts.dev_dir)
    else:
        saved = json.loads(Path("counts.json").read_text())
        results = corrected({k:estimate(*v) for k,v in saved.items()})
    print(json.dumps(results, ensure_ascii=False, indent=2))
