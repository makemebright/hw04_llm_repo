"""Выбор общего промпта на 64 задачах train, не использованных для обучения."""
import json
from pathlib import Path
import statistics
import subprocess
import sys

from common import LIMIT, jsonl, read_rows, save, sha, training_pool
from compact import EXAMPLES, PROFILES
from predict import check_rows, adapter_id
from prepare import verified
from score import score, is_correct

PRIMARY = ("base", "dpo", "grpo")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run(*args):
    print("▶", *args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def path_to(model):
    return "none" if model == "base" else f"runs/{model}/adapter"


def prediction(name, src, dest, profile=None):
    cmd = ["predict.py", "--adapter", path_to(name), "--input", src, "--output", dest, "--resume"]
    if profile:
        cmd.extend(["--profile", profile])
    run(*cmd)
    return checked(name, src, dest, profile)


def checked(name, src, dest, profile=None):
    profile = profile or read("profile.json")["profile"]
    meta = read(Path(dest).with_suffix(".meta.json"))
    sig = meta["signature"]
    expected = dict(input=sha(src), profile=profile, adapter=adapter_id(path_to(name)), limit=LIMIT,
                    generation=sha("compact.py"), base_code=sha("common.py"), greedy=True, batch_size=16)
    if sha(dest) != meta["sha256"] or any(sig.get(k) != v for k,v in expected.items()):
        raise ValueError(f"{dest} несовместим с текущим запуском")
    rows = read_rows(dest)
    check_rows(rows, read_rows(src))
    lengths = meta["lengths"]
    if ([r["id"] for r in rows] != [q["id"] for q in lengths] or
            any(not 0 <= q["tokens"] <= LIMIT for q in lengths)):
        raise ValueError("Невалидная статистика длин")
    return rows, meta


def pilot_rank(stats):
    # Сначала требуется запас по доле ответов с числом у каждого адаптера.
    floor = min(stats[m]["format_count"] for m in ("dpo","grpo"))
    total = sum(v["correct"] for v in stats.values())
    length = sum(v["mean_tokens"] for v in stats.values())
    return (min(63,floor), total, floor, -length)


def pilot():
    # Только задачи вне обучающих 500, демонстраций и прежних отладочных подвыборок.
    samples = training_pool()[700:764]
    train_by_id = {r["id"]:r["answer"] for r in verified("train")}
    if any(not is_correct(s, train_by_id[i]) for i,q,s in EXAMPLES):
        raise ValueError("Неверный пример")
    if len(samples) != 64 or {x["id"] for x in samples} & {e[0] for e in EXAMPLES}:
        raise ValueError("Проверить подвыборку")
    src = "pilot/input.jsonl"
    jsonl(src, ({"id":x["id"], "question":x["question"]} for x in samples))
    results = {}
    for profile in PROFILES:
        stats = {}
        for m in PRIMARY:
            rows, meta = prediction(m,src,f"pilot/{profile}_{m}.jsonl",profile)
            res = score(rows, samples)
            stats[m] = dict(correct=sum(res["correct"].values()),
                            format_count=sum(r["answer"] is not None for r in rows),
                            mean_tokens=statistics.mean(r["tokens"] for r in meta["lengths"]))
            print(profile, m, stats[m])
        results[profile] = stats
    chosen = max(PROFILES, key=lambda p:pilot_rank(results[p]))
    save("pilot/scores.json", results)
    save("pilot/profile.json", {"profile": chosen})
    print("Единый вариант для всех моделей", chosen)
    if pilot_rank(results[chosen])[0] < 63:
        print("На пилоте есть риск не пройти 95%. Сверьте результат на dev.")


if __name__ == "__main__":
    pilot()
