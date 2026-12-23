"""GRPO: 500 задач по 4 решения, всего 2000 генераций, как при сборе пар DPO."""
import argparse
from pathlib import Path

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from common import GROUP, LIMIT, SAMPLE, prompt, training_pool
from score import is_correct
from train_utils import base, common_args, fit, lora

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
out = Path("smoke" if args.smoke else "runs") / "grpo"
if (out / "done.json").exists():
    raise SystemExit(f"{out}: уже обучено")


def correct(completions, answer, **kwargs):
    return [float(is_correct(text, ref)) for text, ref in zip(completions, answer)]


model, tok = base()
data = Dataset.from_list([
    dict(prompt=prompt(tok, r["question"]), answer=r["answer"]) for r in training_pool()[:500]
])
config = GRPOConfig(**common_args(out, args.smoke), learning_rate=1e-5, num_train_epochs=1,
                    per_device_train_batch_size=2 * GROUP, num_generations=GROUP,
                    max_completion_length=LIMIT, **SAMPLE)
trainer = GRPOTrainer(model=model, args=config, train_dataset=data, processing_class=tok,
                      reward_funcs=correct, peft_config=lora())
fit(trainer, out, dict(method="grpo", lr=1e-5, generations=len(data) * GROUP))
