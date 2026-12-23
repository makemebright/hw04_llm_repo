"""Предсказания на любом JSONL с id, question. Эталоны не читаются моделью."""
import argparse
import json
from pathlib import Path
import time

from common import LIMIT, MODEL, REVISION, SEED, jsonl, load_model, read_rows, save, sha
from score import extract_answer
from compact import generate, PROFILES


def adapter_id(adapter):
    if Path(adapter).is_dir():
        return {file: sha(Path(adapter) / file) for file in ("adapter_config.json", "adapter_model.safetensors")}
    return adapter


def check_rows(rows, inputs):
    if [r["id"] for r in rows] != [q["id"] for q in inputs]:
        raise ValueError("ID ответов должны совпадать с входом в исходном порядке")
    for row in rows:
        if set(row) != {"id", "text", "answer"} or not isinstance(row["text"], str):
            raise ValueError(f"Ошибка формата {row.get('id')}")
        if row["answer"] != extract_answer(row["text"]):
            raise ValueError(f"Поле answer не соответствует text у {row['id']}")


def predict(adapter, input_path, output, batch_size=16, resume=False, profile=None):
    import torch
    from transformers import set_seed
    if profile is None:
        chosen = Path(__file__).with_name("profile.json")
        profile = json.loads(chosen.read_text(encoding="utf-8"))["profile"]
    if profile not in PROFILES:
        raise ValueError("Неизвестный вариант промпта")
    output = Path(output)
    if Path(input_path).resolve() == output.resolve():
        raise ValueError("Совпали входной и выходной файлы")
    rows = read_rows(input_path)
    if any(not isinstance(r.get("question"), str) or not r["question"].strip() for r in rows):
        raise ValueError("Нужны непустые текстовые вопросы")
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    signature = dict(model=MODEL, revision=REVISION, input=sha(input_path), adapter=adapter_id(adapter),
                     generation=sha(Path(__file__).with_name("compact.py")), base_code=sha(Path(__file__).with_name("common.py")), limit=LIMIT,
                     batch_size=batch_size, profile=profile, greedy=True, device=device, torch=str(torch.__version__))
    state_path = output.with_suffix(".progress.json")
    meta_path = output.with_suffix(".meta.json")
    done = []
    if resume and meta_path.exists() and output.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["signature"] != signature or sha(output) != meta["sha256"]:
            raise ValueError(f"Изменилась конфигурация или файл {output}, запустите без --resume в новом каталоге")
        check_rows(read_rows(output), rows)
        print(f"{output}: проверено {len(rows)} готовых ответов")
        return
    if resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["signature"] != signature:
            raise ValueError(f"Несовместимый промежуточный файл {state_path}")
        done = state["rows"]
        if [r["id"] for r in done] != [r["id"] for r in rows[:len(done)]]:
            raise ValueError("Некорректный порядок id в сохранённой части")
    set_seed(SEED)
    model, tok = load_model(adapter)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for i in range(len(done), len(rows), batch_size):
        batch = rows[i:i+batch_size]
        start = time.monotonic()
        results = generate(model, tok, [q["question"] for q in batch], profile)
        elapsed = time.monotonic() - start
        peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
        for row, answer in zip(batch, results, strict=True):
            done.append(dict(id=row["id"], **answer, seconds=elapsed/len(batch), peak_mb=peak))
        if resume:
            save(state_path, dict(signature=signature, rows=done))
        print(f"{output}: {len(done)}/{len(rows)}, {elapsed:.1f} с/батч", flush=True)
    public = [{k: r[k] for k in ("id", "text", "answer")} for r in done]
    check_rows(public, rows)
    jsonl(output, public)
    lengths = [{k: r[k] for k in ("id", "tokens", "truncated")} for r in done]
    save(meta_path, dict(signature=signature, sha256=sha(output), lengths=lengths,
                         seconds=sum(r["seconds"] for r in done), peak_mb=max(r["peak_mb"] for r in done)))
    state_path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="none, каталог LoRA или Hugging Face ID")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="продолжить после проверенной последней пачки")
    parser.add_argument("--profile", choices=PROFILES, help="только для выбора на train")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Нужен положительный batch-size")
    predict(args.adapter, args.input, args.output, args.batch_size, args.resume, args.profile)
