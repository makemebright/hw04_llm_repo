"""Проверка сохранённого эксперимента на CPU. Нужны данные курса и NumPy."""
import csv
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from common import LIMIT, MODEL, REVISION, SEED, read_rows, sha, training_pool
from paired import from_dev
from prepare import verified
from score import extract_answer, is_correct, same_number, score

E = Path("evidence")
MODELS = ("base", "dpo", "grpo", "dpo_beta05")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check(ok, label):
    if not ok:
        raise ValueError(f"Расхождение в проверке {label}")


def predictions(stem, model, ref, input_hash=None):
    """Сверка каждой строки, хешей, протокола генерации и числа токенов."""
    path = Path(stem + ".jsonl")
    meta = load(E / (stem + ".meta.json"))
    sig = meta["signature"]
    check(sha(path) == meta["sha256"], path)
    expected = dict(model=MODEL, revision=REVISION, base_code=sha("common.py"),
                    generation=sha("compact.py"), greedy=True, limit=LIMIT,
                    batch_size=16, profile=load("profile.json")["profile"])
    if input_hash:
        expected["input"] = input_hash
    check(all(sig[k] == v for k, v in expected.items()), stem + " · параметры")
    if model == "base":
        check(sig["adapter"] == "none", stem)
    else:
        expected_sha = load(E / "adapters.json")[model]["weights_sha256"]
        check(sig["adapter"]["adapter_model.safetensors"] == expected_sha, stem)
    rs = read_rows(path)
    for r, q, length in zip(rs, ref, meta["lengths"], strict=True):
        check(set(r) == {"id", "text", "answer"} and r["id"] == q["id"] == length["id"], path)
        check(extract_answer(r["text"]) == r["answer"], r["id"])
        n = length["tokens"]
        check(0 <= n <= LIMIT and length["truncated"] == (n == LIMIT), r["id"])
    fmt = [r for r in rs if r["answer"] is not None]
    bare = sum(not any(c.isdigit() for c in r["text"].partition("####")[0]) for r in fmt)
    repeat = sum(r["text"].count("####") > 1 for r in rs)
    clipped = {row["id"] for row in meta["lengths"] if row["truncated"]}
    missing = {r["id"] for r in rs if r["answer"] is None}
    print(f"{stem} · формат {len(fmt)}/{len(rs)}, без цифр до маркера {bare}, "
          f"повтор маркера {repeat}, пропуск при лимите {len(clipped & missing)}/{len(missing)}")
    return rs, meta


def budget():
    bank = table(E / "collection.csv")
    check([x["id"] for x in bank] == [r["id"] for r in training_pool()[:500]], "подвыборка")
    distribution = Counter(int(x["correct"]) for x in bank)
    pairs = [x for x in bank if 0 < int(x["correct"]) < 4]
    print("Группы по числу верных ответов", sorted(distribution.items()))
    print("Время сбора, мин", round(sum(float(x["seconds"]) for x in bank) / 60, 2))
    print("Пар", len(pairs), "форматированных отрицательных", sum(int(x["rejected_formatted"]) for x in pairs))
    log = table(E / "grpo_steps.csv")
    check([int(x["step"]) for x in log] == list(range(1, 251)), "шаги GRPO")
    for m in MODELS[1:]:
        info = load(E / f"{m}_done.json")
        check(info["generations"] == len(bank)*4 == len(log)*8, "бюджет")
        if m.startswith("dpo"):
            check(info["pairs"] == len(pairs), m)
            rows = table(E / f"{m}_steps.csv")
            check(len(rows) == info["steps"], m)
            print(m, "доля предпочтений за 25 последних шагов",
                  mean(float(x["rewards/accuracies"]) for x in rows[-25:]))
    print("Средняя награда", mean(float(r["reward"]) for r in log),
          "групп с нулевой дисперсией", int(2*sum(float(r["frac_reward_zero_std"]) for r in log)))
    ex = load(E / "reward_example.json")
    target = next(x["answer"] for x in verified("train") if x["id"] == ex["id"])
    print(ex["id"], ex["chosen"].splitlines()[-1], "зачтено метрикой", is_correct(ex["chosen"], target))


def main():
    budget()
    dev, test = verified("dev"), verified("test_inputs")
    metrics = load("metrics.json")
    initial = table(E / "initial_dev.csv")
    check([r["id"] for r in initial] == [r["id"] for r in dev], "v2 dev")
    experiments = table("experiments.csv")
    check([x["name"] for x in experiments] == list(MODELS), "модели")
    for exp in experiments:
        m = exp["name"]
        rs, meta = predictions(f"dev_answers_{m}", m, dev, sha("data/dev.jsonl"))
        result = score(rs, dev)
        n = sum(result["correct"].values())
        length = mean(x["tokens"] for x in meta["lengths"])
        check(n == metrics["dev"][m]["correct"] and round(result["accuracy"],6) ==
              float(exp["dev_accuracy"]) and round(length,2) == float(exp["mean_answer_tokens"]), m)
        train = load(E / f"{m}_done.json") if m != "base" else {}
        check(float(exp["train_minutes"]) == round(train.get("seconds",0)/60,1)
              and int(exp["generations"]) == train.get("generations",0), m + " · время и бюджет")
        pairs = [(r, x, q) for r,x,q in zip(initial,rs,dev) if r[m] and x["answer"] is not None]
        old = sum(same_number(r[m], q["answer"]) for r,q in zip(initial,dev))
        a = sum(same_number(r[m], q["answer"]) for r,x,q in pairs)
        b = sum(result["correct"][q["id"]] for r,x,q in pairs)
        print(f"  Верно v2 → v3 {old} → {n}. Среди {len(pairs)} с числом в обоих прогонах {a} → {b}.")
    contrasts = from_dev(".")
    for name, row in contrasts.items():
        check(row == metrics["paired"][name], name)
        print(f"{name} · {row['pp']:+.2f} п.п., p={row['p']:.6g}, Holm={row['holm']:.6g}")
    subset = random.Random(SEED).sample(test, 64)
    for m in MODELS[:3]:
        rs, meta = predictions(f"test_answers_{m}", m, test, sha("data/test_inputs.jsonl"))
        t = metrics["test"][m]
        check(meta["sha256"] == t["sha256"], m)
        numeric = sum(x["answer"] is not None for x in rs)
        check(numeric == t["formatted"], m)
        if m != "base":
            # Здесь проверяем сводку. Для нового замера нужен recheck.py --regenerate.
            rep = t["reproduction"]
            orig = {r["id"]: r["answer"] for r in rs}
            missing = {r["id"] for r in subset if orig[r["id"]] is None}
            diff = set(rep["different"])
            check(missing <= diff <= {r["id"] for r in subset}, m + " · подвыборка")
            hits = len(subset) - len(diff)
            denom = len(subset) - len(missing)
            check(hits == rep["matches"] and denom == rep["original_numeric"] and len(subset) == rep["n"], m)
            print(f"  По журналу совпало {hits}/{len(subset)}, среди исходных чисел {hits}/{denom}.")
            check(numeric/len(rs) >= .95 and hits/len(subset) >= .90, "пороги " + m)
    print("Сохранённые ответы, метрики, бюджет и сводка повтора согласованы.")


if __name__ == "__main__":
    main()
