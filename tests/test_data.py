from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src_data import load_dataset

def test_loader_with_local_sample(tmp_path, monkeypatch):
    import src_data
    monkeypatch.setattr(src_data, "DATA_DIR", tmp_path)
    (tmp_path / "SMSSpamCollection").write_text(
        "ham\tHey, are we meeting today?\nspam\tWin a free prize now!\n",
        encoding="utf-8"
    )
    df = load_dataset(download=False)
    assert list(df.columns) == ["label", "message"]
    assert set(df["label"]) == {"ham", "spam"}
    assert len(df) == 2
