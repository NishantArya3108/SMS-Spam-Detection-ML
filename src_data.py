"""Dataset loading utilities for the SMS Spam Detection project."""
from __future__ import annotations
import csv
import io
import urllib.request
import zipfile
from pathlib import Path
import re


def clean_text(text: str) -> str:
    """Clean and normalize SMS messages."""
    text = str(text).lower()

    # Replace URLs with a common token
    text = re.sub(r"http\S+|www\.\S+", " URL ", text)

    # Preserve useful numbers and spam-related symbols
    text = re.sub(r"[^a-z0-9£$€!?.,' ]+", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text



DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

def load_dataset(download: bool = True):
    """Load UCI SMS Spam Collection; supports a local data/SMSSpamCollection file."""
    import pandas as pd

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    local_candidates = [
        DATA_DIR / "SMSSpamCollection",
        DATA_DIR / "SMSSpamCollection.txt",
        DATA_DIR / "SMSSpamCollection.tsv",
    ]
    local_file = next((p for p in local_candidates if p.exists()), None)

    if local_file is not None:
        raw = local_file.read_text(encoding="utf-8", errors="replace")
    elif download:
        try:
            request = urllib.request.Request(
                DATA_URL, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = response.read()
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                member = next(
                    (n for n in archive.namelist() if n.endswith("SMSSpamCollection")),
                    None,
                )
                if member is None:
                    raise ValueError("The downloaded archive does not contain SMSSpamCollection.")
                raw = archive.read(member).decode("utf-8", errors="replace")
        except Exception as exc:
            raise RuntimeError(
                "Could not download the UCI dataset. Check your internet connection "
                "or place the file named 'SMSSpamCollection' inside the data/ folder."
            ) from exc
    else:
        raise FileNotFoundError(
            "Dataset not found. Put SMSSpamCollection in the data/ folder or enable download."
        )

    rows = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) == 2:
            rows.append((parts[0].strip().lower(), parts[1].strip()))

    df = pd.DataFrame(rows, columns=["label", "message"])
    df = df[df["label"].isin(["ham", "spam"])].copy()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["message"].ne("")]
    df = df.drop_duplicates(subset=["label", "message"]).reset_index(drop=True)

    if df.empty or df["label"].nunique() != 2:
        raise ValueError("Dataset is empty or does not contain both ham and spam labels.")
    return df
