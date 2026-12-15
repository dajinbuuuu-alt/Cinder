"""Download a training corpus to data/raw/.

    python tools/get_data.py tinystories   # ~1.8 GB text, best for a small model
    python tools/get_data.py shakespeare   # ~1 MB, the 2-minute smoke corpus

Then:  python -m cinder.data prep --text data/raw/*.txt --out data/cinder --vocab 4096
"""

import os
import sys
import urllib.request

SOURCES = {
    "tinystories": [
        ("TinyStoriesV2-GPT4-train.txt",
         "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"),
        ("TinyStoriesV2-GPT4-valid.txt",
         "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"),
    ],
    "shakespeare": [
        ("tinyshakespeare.txt",
         "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"),
    ],
}


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "tinystories"
    os.makedirs("data/raw", exist_ok=True)
    for name, url in SOURCES[which]:
        dest = os.path.join("data/raw", name)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"skip {name} (already there)")
            continue
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(url, dest + ".part")
        os.replace(dest + ".part", dest)
        print(f"  -> {dest} ({os.path.getsize(dest) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
