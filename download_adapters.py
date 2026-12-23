"""Загрузка двух опубликованных LoRA из релиза v1.0, без перезаписи чужих весов."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
import zipfile

from common import sha

BASE = "https://github.com/makemebright/hw04_llm_repo/releases/download/v1.0"
ARCHIVES = {
    "dpo": "03f6460edb505a9a80b4a884938fb874458a3c154ccf2815d49e7efc8406fb19",
    "grpo": "f3bdacca473f70a2acba912ff63bc6fe24ab4079f1f66f2bcf215a890ae2833b",
}


def install(method, local):
    files = ("adapter_config.json", "adapter_model.safetensors")
    meta = Path(f"evidence/test_answers_{method}.meta.json")
    expected = json.loads(meta.read_text())["signature"]["adapter"]
    dest = Path("runs") / method / "adapter"
    for name in files:
        p = dest / name
        if p.exists() and sha(p) != expected[name]:
            raise FileExistsError(f"В {p} другие данные. Используйте чистую копию репозитория.")
    if all((dest / name).is_file() for name in files):
        print(method, "уже установлен, SHA-256 совпадают")
        return
    archive = f"adapter_{method}.zip"
    if local is None:
        with urlopen(f"{BASE}/{archive}", timeout=120) as stream:
            body = stream.read(64 * 1024**2)
    else:
        body = (local / archive).read_bytes()
    if hashlib.sha256(body).hexdigest() != ARCHIVES[method]:
        raise ValueError(f"{archive} не совпадает с релизом v1.0")
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        payload = {name: z.read(name) for name in files}
    for name, blob in payload.items():
        if hashlib.sha256(blob).hexdigest() != expected[name]:
            raise ValueError(f"{method}/{name} не совпадает с сохранённым запуском")
    dest.mkdir(exist_ok=True, parents=True)
    for name, blob in payload.items():
        if not (dest / name).exists():
            with (dest / name).open("xb") as f:
                f.write(blob)
    print(method, dest, "SHA-256 архива, конфигурации и весов проверены")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="каталог с уже скачанными ZIP")
    args = parser.parse_args()
    for tag in ARCHIVES:
        install(tag, args.local)
