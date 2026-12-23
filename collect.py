"""Четыре независимых ответа базовой модели на каждую задачу train."""
import argparse
from itertools import product
from pathlib import Path
import time

from common import GROUP, SEED, generate, jsonl, load_model, read_rows, save, sha, training_pool
from score import is_correct


def tasks(pilot):
    pool = training_pool()
    return pool[500:508] if pilot else pool[:500]


def choose(candidates, answer):
    good = [i for i, a in enumerate(candidates) if is_correct(a["text"], answer)]
    bad = [i for i in range(len(candidates)) if i not in good]
    if not good or not bad:
        return None
    # Приоритет содержательному решению и минимальной разнице длин.
    def key(pair):
        pos, neg = (candidates[i] for i in pair)
        bare = not any(c.isdigit() for c in pos["text"].partition("####")[0])
        return (bare, abs(pos["tokens"] - neg["tokens"]), pair)
    i, j = min(product(good, bad), key=key)
    return dict(chosen=candidates[i]["text"], rejected=candidates[j]["text"], i=i, j=j)


def build_pairs(rows, samples):
    if [r["id"] for r in rows] != [s["id"] for s in samples]:
        raise ValueError("Состав или порядок выборки не совпадает с планом")
    pairs = []
    for row, item in zip(rows, samples, strict=True):
        if len(item["samples"]) != GROUP:
            raise ValueError("Пропуск генераций")
        p = choose(item["samples"], row["answer"])
        if p:
            pairs.append({"id": row["id"], **p})
    return pairs


def collect(pilot):
    import torch
    from transformers import set_seed
    rows = tasks(pilot)
    folder = Path("pilot" if pilot else "runs")
    path = folder / "samples.jsonl"
    samples = read_rows(path) if path.exists() else []
    batch = 2 if pilot else 4
    build_pairs(rows[:len(samples)], samples)
    if len(samples) < len(rows):
        if not pilot and not torch.cuda.is_available():
            raise SystemExit("Основной запуск рассчитан на T4. Для проверки на CPU есть --pilot.")
        set_seed(SEED)
        model, tok = load_model()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        for i in range(len(samples), len(rows), batch):
            start = time.monotonic()
            set_seed(SEED + i)
            part = rows[i:i+batch]
            answers = generate(model, tok, [r["question"] for r in part], k=GROUP)
            elapsed = time.monotonic() - start
            for j, r in enumerate(part):
                samples.append(dict(id=r["id"], samples=answers[j*GROUP:(j+1)*GROUP],
                                    seconds=elapsed/len(part),
                                    peak_mb=torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0))
            jsonl(path, samples)
            print(f"{len(samples)}/{len(rows)} задач, {len(samples)*GROUP} генераций, {elapsed:.1f} с/батч", flush=True)
    pairs = build_pairs(rows, samples)
    jsonl(folder / "pairs.jsonl", pairs)
    print(f"{len(pairs)} пар на {len(rows)} задач")
    if not pairs:
        raise RuntimeError("Ни одна группа не содержит пары")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    collect(parser.parse_args().pilot)
