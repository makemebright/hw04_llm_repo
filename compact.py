"""Единый протокол жадного вывода для базы и всех LoRA. Обучение использует common.py."""
import re
import torch
from transformers import StoppingCriteria, StoppingCriteriaList
from common import LIMIT
from score import extract_answer

# Сокращённые примеры из train. Список фиксируется до сравнения на dev.
EXAMPLES = [
    ("tr_0023", "Patrick is half Robert's age. Robert will turn 30 in two years. How old is Patrick now?",
     "Robert now: 30 - 2 = 28\nPatrick: 28 / 2 = 14\n#### 14"),
    ("tr_0070", "Tim buys 3 dozen eggs at $0.50 each. How much does he pay?",
     "Eggs: 3 * 12 = 36\nCost: 36 * 0.50 = 18\n#### 18"),
    ("tr_0160", "Justice has 3 ferns, 5 palms and 7 succulents. How many more plants does she need for 24 in all?",
     "Plants: 3 + 5 + 7 = 15\nNeeded: 24 - 15 = 9\n#### 9"),
]
SYSTEM = """Solve each problem with short arithmetic equations only. One brief label per equation.
Keep the solution under 60 words. No introduction, restatement, commentary or LaTeX.
Finish with exactly one line of the form #### number. Use a single numeric answer without units."""


PROFILES = ("labels", "brief", "equations")
EQUATIONS = """Solve the problem in plain arithmetic. Write only the essential equations with digits and operators.
Do not use words, variables, LaTeX or lists. Finish with one separate line: #### followed by a single number."""


def prompt(tok, question, profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown prompt {profile}")
    short = profile == "equations"
    messages = [{"role": "system", "content": EQUATIONS if short else SYSTEM}]
    for _, q, solution in EXAMPLES:
        if short:
            solution = "\n".join(line.split(": ")[-1] for line in solution.splitlines())
        messages += [{"role": "user", "content": q}, {"role": "assistant", "content": solution}]
    suffix = "\nEquations only, then #### and the answer." if short else ""
    if profile == "brief":
        suffix = ("\nUse up to five short lines of calculations with labels. "
                  "Keep each line under ten words. End on a new line with #### and the number.")
    messages.append({"role": "user", "content": question.strip() + suffix})
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


class EndOfAnswer(StoppingCriteria):
    """Stop only after a complete answer line including its newline. EOS also ends generation."""
    line = re.compile(r"(?:^|\n)[ \t]*####[ \t]*-?[ \t]*\$?[ \t]*-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)[ \t]*\r?\n")

    def __init__(self, tok, start):
        self.tok = tok
        self.start = start

    def __call__(self, input_ids, scores, **kwargs):
        # Only the generated suffix is inspected. No logits or reference numbers are used.
        suffix = input_ids[:, max(self.start, input_ids.size(1)-32):].tolist()
        s = self.tok.batch_decode(suffix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return torch.tensor([bool(self.line.search(text)) for text in s], device=input_ids.device, dtype=torch.bool)


def generate(model, tok, questions, profile):
    inputs = tok([prompt(tok, q, profile) for q in questions], padding=True, add_special_tokens=False,
                 return_tensors="pt").to(model.device)
    start = inputs.input_ids.shape[1]
    stop = StoppingCriteriaList([EndOfAnswer(tok, start)])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=model.device.type == "cuda"):
        ids = model.generate(
            **inputs, do_sample=False, num_beams=1, num_return_sequences=1, max_new_tokens=LIMIT,
            use_cache=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, stopping_criteria=stop,
        )
    rows = []
    for tokens in ids[:, start:].tolist():
        while tokens and tokens[-1] == tok.pad_token_id:
            tokens.pop()
        if tokens and tokens[-1] == tok.eos_token_id:
            tokens.pop()
        text = tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        rows.append(dict(text=text, answer=extract_answer(text), tokens=len(tokens), truncated=len(tokens) == LIMIT))
    return rows
