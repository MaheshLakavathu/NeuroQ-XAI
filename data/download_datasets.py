"""
NeuroQ-XAI: Public Dataset Downloader and Caching Script
Automates retrieval of public benchmark datasets from UCI ML Repository and synthetic proxies.
"""

import os
import urllib.request
import sys


DATASET_URLS = {
    "uci_speech_summary": "https://archive.ics.uci.edu/static/public/470/parkinson+s+disease+classification.zip",
    "uci_parkinsons_csv": "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
}


def download_uci_dataset(target_dir: str):
    os.makedirs(target_dir, exist_ok=True)
    csv_target = os.path.join(target_dir, "uci_parkinsons.csv")

    if os.path.exists(csv_target):
        print(f"[Dataset] Found existing UCI dataset at {csv_target}")
        return

    url = DATASET_URLS["uci_parkinsons_csv"]
    print(f"[Dataset] Downloading UCI Parkinson's dataset from: {url} ...")
    try:
        urllib.request.urlretrieve(url, csv_target)
        print(f"[Dataset] Successfully downloaded to {csv_target}")
    except Exception as e:
        print(f"[Dataset] Note: Could not fetch remote file ({e}). Offline sample dataset will be used.")


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    download_uci_dataset(current_dir)
