"""Fetch only the public inputs used by the archived experiments."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

FILES = {
    "data/raw/2wikimultihopqa/dev.json": (
        "https://huggingface.co/datasets/voidful/2WikiMultihopQA/resolve/main/dev.json",
        "48b9bdc69654dc580fda5f935a48b88cb89f11887587310af60d406c8d0111a6"),
    "models/qwen35_tokenizer/tokenizer.json": (
        "https://huggingface.co/Qwen/Qwen3.5-27B/resolve/main/tokenizer.json",
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
}


def main():
    for name, (url, expected) in FILES.items():
        path = Path(__file__).resolve().parent / name
        if path.exists():
            data = path.read_bytes()
        else:
            print("Downloading", url)
            with urlopen(url, timeout=120) as response:
                data = response.read()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}. Check the source version: {url}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
        print("Verified", name)


if __name__ == "__main__":
    main()
