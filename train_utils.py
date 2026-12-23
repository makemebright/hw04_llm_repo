"""Общие части обучения DPO и GRPO."""
import json
import math
import shutil
import time
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import TrainerCallback, set_seed
from transformers.trainer_utils import get_last_checkpoint

from common import SEED, load_model, save


def lora():
    return LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                      target_modules="all-linear", task_type="CAUSAL_LM")


def base():
    set_seed(SEED)
    model, tok = load_model()
    model.float()  # веса и вычисления float32: с fp16 на T4 градиенты получались NaN
    return model, tok


def common_args(out, smoke):
    cuda = torch.cuda.is_available()
    return dict(
        output_dir=str(out), seed=SEED, data_seed=SEED, fp16=False, bf16=False, use_cpu=not cuda,
        gradient_checkpointing=True, logging_steps=1, report_to="none",
        save_strategy="steps", save_steps=25, save_total_limit=1,
        max_steps=2 if smoke else -1,
    )


class Timer(TrainerCallback):
    """Копит время обучения по шагам, в том числе после возобновления."""
    def __init__(self, path):
        self.path = Path(path)
        self.total = json.loads(self.path.read_text())["seconds"] if self.path.exists() else 0.0

    def on_train_begin(self, *a, **k):
        self.last = time.monotonic()

    def on_step_end(self, *a, **k):
        now = time.monotonic()
        self.total += now - self.last
        self.last = now
        save(self.path, {"seconds": self.total})


def check_weights(trainer):
    """Останавливает запуск, если веса LoRA стали NaN или не изменились."""
    weights = [p.detach() for n, p in trainer.model.named_parameters() if "lora_B" in n]
    if not weights or not all(torch.isfinite(p).all() for p in weights):
        raise RuntimeError("Веса LoRA содержат NaN/inf: адаптер непригоден")
    # У GRPO без разброса наград в группе градиент честно равен нулю.
    signal = any(x.get("frac_reward_zero_std", 0) < 1 for x in trainer.state.log_history if "loss" in x)
    if signal and not any(p.abs().sum() > 0 for p in weights):
        raise RuntimeError("Веса LoRA не изменились: обучение не идёт")
    print("Веса LoRA конечны, проверка пройдена", flush=True)


def fit(trainer, out, meta):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    timer = Timer(out / "time.json")
    trainer.add_callback(timer)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    last = get_last_checkpoint(str(out))
    print("Старт с", last or "начала", flush=True)
    trainer.train(resume_from_checkpoint=last)
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
    log = [{k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in x.items()}
           for x in trainer.state.log_history]
    save(out / "log.json", log)
    check_weights(trainer)
    trainer.save_model(str(out / "adapter"))
    save(out / "done.json", dict(meta, seconds=timer.total, peak_mb=peak, steps=trainer.state.global_step))
    for checkpoint in out.glob("checkpoint-*"):
        shutil.rmtree(checkpoint)
