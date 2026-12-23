"""DPO на парах из collect.py."""
import argparse
from pathlib import Path

from datasets import Dataset
from trl import DPOConfig, DPOTrainer

from common import prompt, read_rows, training_pool
from train_utils import base, common_args, fit, lora

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--beta", type=float, default=0.1)
parser.add_argument("--name", default="dpo")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
out = Path("smoke" if args.smoke else "runs") / args.name
if (out / "done.json").exists():
    raise SystemExit(f"{out}: уже обучено")

model, tok = base()
questions = {r["id"]: r["question"] for r in training_pool()}
pairs = read_rows("runs/pairs.jsonl")
data = Dataset.from_list([
    dict(prompt=prompt(tok, questions[p["id"]]), chosen=p["chosen"], rejected=p["rejected"]) for p in pairs
])
config = DPOConfig(**common_args(out, args.smoke), beta=args.beta, learning_rate=1e-5,
                   per_device_train_batch_size=4, num_train_epochs=3, max_length=None)
trainer = DPOTrainer(model=model, args=config, train_dataset=data, processing_class=tok, peft_config=lora())
fit(trainer, out, dict(method="dpo", beta=args.beta, lr=1e-5, pairs=len(pairs), generations=2000))
