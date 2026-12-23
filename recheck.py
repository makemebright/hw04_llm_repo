"""Проверка формата и повторной генерации. Не использует тестовые эталоны."""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
import math
import subprocess
import sys

from common import SEED, read_rows, jsonl, save, sha
from prepare import verified
from predict import check_rows
from score import ANSWER_RE, same_number, extract_answer


def describe(rows):
    data = Counter()
    missing, conflicting = [], []
    for r in rows:
        t = r["text"]
        numbers = [extract_answer(m.group()) for m in ANSWER_RE.finditer(t)]
        if not numbers:
            missing.append(r["id"])
        if any(not same_number(n, numbers[0]) for n in numbers[1:]):
            conflicting.append(r["id"])
        data["repeat"] += t.count("####") > 1
        data["no_digits_before"] += bool(numbers) and not re.search(r"\d", t.partition("####")[0])
    count = len(rows)-len(missing)
    return dict(n=len(rows), formatted=count, share=count/len(rows), target=math.ceil(.95*len(rows)),
                missing_ids=missing, conflicting_ids=conflicting, **data)


def verify(test_file, original, model, adapter):
    inputs = read_rows(test_file)
    dest = test_file.parent / f"rerun_{model}.jsonl"
    subprocess.run([sys.executable, "-u", "predict.py", "--adapter", adapter, "--input", str(test_file),
                    "--output", str(dest)], check=True)
    rep = read_rows(dest)
    check_rows(rep, inputs)
    old = {r["id"]: r["answer"] for r in original}
    hits = [same_number(r["answer"], old[r["id"]]) for r in rep]
    numeric = sum(old[r["id"]] is not None for r in rep)
    return dict(n=len(hits), matches=sum(hits), original_numeric=numeric, share=sum(hits)/len(hits),
                among_numeric=sum(hits)/numeric if numeric else None,
                different=[r["id"] for r, ok in zip(rep, hits) if not ok])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true", help="снова запустить predict.py на 64 вопросах")
    parser.add_argument("--dpo", default="runs/dpo/adapter")
    parser.add_argument("--grpo", default="runs/grpo/adapter")
    args = parser.parse_args()
    inputs = verified("test_inputs")
    folder = Path("checks")
    folder.mkdir(exist_ok=True)
    part = folder / "inputs.jsonl"
    results = {}
    if args.regenerate:
        jsonl(part, random.Random(SEED).sample(inputs, 64))
    for model in ["base", "dpo", "grpo"]:
        path = Path(f"test_answers_{model}.jsonl")
        rows = read_rows(path)
        check_rows(rows, inputs)
        info = describe(rows)
        info["sha256"] = sha(path)
        print(f"{model}  {info['formatted']}/{info['n']}  {info['share']:.2%}  повторов {info['repeat']}")
        if model != "base" and info["share"] < .95:
            print("  До порога 95% не хватает", info["target"]-info["formatted"])
        if model != "base" and args.regenerate:
            result = verify(part, rows, model, getattr(args, model))
            info["reproduction"] = result
            print(f"  Совпало чисел {result['matches']}/64 ({result['share']:.2%}), два null не засчитываются")
        results[model] = info
        save(folder / ("reproduction.json" if args.regenerate else "format.json"), results)


if __name__ == "__main__":
    main()
