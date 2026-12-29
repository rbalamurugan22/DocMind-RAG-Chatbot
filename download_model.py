"""
Download the embedding model into model/. Run once, on Render as part of the build:

    python download_model.py

It is all-MiniLM-L6-v2 with small (8-bit) numbers: 23 MB instead of 90 MB.
"""

import hashlib
import os
import urllib.request

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
SOURCE = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
FILES = {  # name: (path, SHA-256)
    "model.onnx": ("onnx/model_quint8_avx2.onnx", "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
    "tokenizer.json": ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
}


def main():
    os.makedirs(FOLDER, exist_ok=True)
    for name, (path, expected) in FILES.items():
        target = os.path.join(FOLDER, name)
        if os.path.exists(target) and hashlib.sha256(open(target, "rb").read()).hexdigest() == expected:
            continue
        data = urllib.request.urlopen(SOURCE + path, timeout=120).read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"{name}: the download is damaged or was changed.")
        with open(target, "wb") as f:
            f.write(data)
        print(f"{name}: {len(data) // 1024} KB")


if __name__ == "__main__":
    main()
