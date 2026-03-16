"""Download landmark ML papers from arXiv for the document corpus.

Usage:
    python scripts/download_papers.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

# Landmark ML/AI papers — arXiv IDs and filenames
PAPERS = {
    "attention_is_all_you_need.pdf": "1706.03762",
    "bert.pdf": "1810.04805",
    "rag.pdf": "2005.11401",
    "gpt2.pdf": "1908.04913",  # Language Models are Unsupervised Multitask Learners (not on arxiv, OpenAI)
    "word2vec.pdf": "1301.3781",
    "resnet.pdf": "1512.03385",
    "dropout.pdf": "1207.0580",
    "batch_normalization.pdf": "1502.03167",
    "adam_optimizer.pdf": "1412.6980",
    "generative_adversarial_nets.pdf": "1406.2661",
    "variational_autoencoders.pdf": "1312.6114",
    "seq2seq.pdf": "1409.3215",
    "neural_machine_translation.pdf": "1409.0473",
    "elmo.pdf": "1802.05365",
    "xlnet.pdf": "1906.08237",
}


def download_papers(output_dir: Path = Path("docs/arxiv")) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename, arxiv_id in PAPERS.items():
        output_path = output_dir / filename
        if output_path.exists():
            print(f"  [skip] {filename} already exists")
            continue

        url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        print(f"  [download] {filename} from {url}")
        try:
            urllib.request.urlretrieve(url, output_path)
            print(f"  [ok] {filename} ({output_path.stat().st_size / 1024:.0f} KB)")
        except Exception as e:
            print(f"  [error] {filename}: {e}")

    print(f"\nDone. Papers saved to {output_dir}/")


if __name__ == "__main__":
    download_papers()
