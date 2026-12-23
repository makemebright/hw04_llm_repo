"""Общий контракт для обучения и всех трёх запусков predict.py."""
import hashlib
import json
import os
from pathlib import Path

from score import extract_answer

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SEED = 2604
GROUP = 4
LIMIT = 256
SAMPLE = dict(temperature=0.9, top_p=0.95, top_k=0, repetition_penalty=1.0)
# Короткий пример по tr_0020. Его исключаем из пула train и из пилота.
INSTRUCTION = """Solve the word problem step by step. Use one short, labeled equation per line.
Check units and answer exactly what was asked. Do not copy the question. No LaTeX.
End with a separate line containing #### and the final number only."""


def prompt(tokenizer, question):
    messages = [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": "Mark plays 20 and then 35 minutes of a 90-minute game. How long is he on the sideline?"},
        {"role": "assistant", "content": "Minutes played: 20 + 35 = 55\nMinutes on sideline: 90 - 55 = 35\n#### 35"},
        {"role": "user", "content": question.strip()},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ids = [r["id"] for r in rows]
    if not rows or len(set(ids)) != len(rows) or not all(isinstance(i, str) and i for i in ids):
        raise ValueError(f"{path}: пустой файл, невалидные или повторные id")
    return rows


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def save(path, obj):
    write(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def jsonl(path, rows):
    write(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))


def training_pool():
    from prepare import verified
    rows = verified("train")
    return sorted(
        (r for r in rows if r["id"] != "tr_0020"),
        key=lambda r: hashlib.sha256(f"{SEED}/{r['id']}".encode()).digest(),
    )


def load_model(adapter="none"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = os.environ.get("HW4_MODEL_DIR")
    src = local or MODEL
    rev = {} if local else {"revision": REVISION}
    tok = AutoTokenizer.from_pretrained(src, padding_side="left", **rev)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        src, dtype=torch.float32 if cuda else torch.bfloat16, attn_implementation="sdpa", **rev
    )
    if adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.generation_config.pad_token_id = tok.pad_token_id
    model.generation_config.eos_token_id = tok.eos_token_id
    return model.to("cuda" if cuda else "cpu").eval(), tok


def generate(model, tok, questions, k=1):
    """Жадный вывод при k=1. Для сбора DPO возвращаем k сэмплов подряд на вопрос."""
    import torch
    prompts = [prompt(tok, q) for q in questions]
    inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
    sampling = SAMPLE if k > 1 else {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=model.device.type == "cuda"):
        ids = model.generate(
            **inputs, do_sample=k > 1, num_beams=1, num_return_sequences=k,
            max_new_tokens=LIMIT, use_cache=True, pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id, **sampling,
        )
    tail = ids[:, inputs.input_ids.shape[1]:].tolist()
    results = []
    for tokens in tail:
        stop = tokens.index(tok.eos_token_id) if tok.eos_token_id in tokens else len(tokens)
        text = tok.decode(tokens[:stop], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        results.append(dict(text=text, answer=extract_answer(text), tokens=stop, truncated=stop == LIMIT))
    return results
