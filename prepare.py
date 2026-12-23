"""Получение ровно той версии данных, для которой определён эксперимент."""
from pathlib import Path
from urllib.request import urlopen
import json

from common import read_rows, sha
from score import is_correct

COMMIT = "1347d27bbeef34551cee8e9ac4983541487af2f4"
SOURCE = f"https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/{COMMIT}/homeworks/hw04_dpo_grpo"
FILES = {
    "train": (7173, "580526f3e24eb925a5eeae0211ce9df3a201b21cb924e1f3195b24030736849d"),
    "dev": (300, "6e81b459044e220ed198f35a109005287dcd5d8f1b9f67e339e012f072fcabe2"),
    "test_inputs": (1319, "4a21b4eb450162769fca6a3ca9d366a3139f14f082785a5410be3b59f680fc08"),
}


def verified(split):
    path = Path("data") / f"{split}.jsonl"
    n, checksum = FILES[split]
    if sha(path) != checksum:
        raise ValueError(f"{path}: не совпал SHA-256, проверьте версию файла")
    rows = read_rows(path)
    if len(rows) != n:
        raise ValueError(f"{path}: ожидалось {n} задач")
    return rows


def main():
    Path("data").mkdir(exist_ok=True)
    questions = set()
    for name, (n, checksum) in FILES.items():
        path = Path(f"data/{name}.jsonl")
        if not path.exists():
            tmp = path.with_suffix(".part")
            with urlopen(f"{SOURCE}/{path}", timeout=90) as f:
                tmp.write_bytes(f.read())
            if sha(tmp) != checksum:
                raise ValueError(f"Ошибка загрузки {path}")
            tmp.replace(path)
        rows = verified(name)
        for row in rows:
            key = row["question"]
            if key in questions:
                raise ValueError(f"Повтор вопроса {row['id']}")
            questions.add(key)
            if name == "test_inputs":
                if set(row) != {"id", "question"}:
                    raise ValueError("Нарушена схема test_inputs")
            elif not is_correct(row["solution"], row["answer"]):
                raise ValueError(f"Несогласованный эталон {row['id']}")
        print(f"{name}: {n} задач, SHA-256 OK")


if __name__ == "__main__":
    main()
