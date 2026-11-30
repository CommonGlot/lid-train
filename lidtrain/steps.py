"""The steps after the data: train, quantize, and a quick check on the held-out lines.

The full evaluation (CommonLID, FLORES+, UDHR-LID, SmolSent, calibration by length, competitors) is done by
CommonGlot/lid-eval on the model files written here.
"""
import json
import platform
import random
import time
from pathlib import Path

import fasttext


def train(train_file: Path, rec: dict, out: Path, threads: int, dictionary_cache: Path = None, log=print) -> dict:
    """Train with the recipe's trainer and write OUT/model.bin and OUT/training.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    args = dict(rec["args"], input=str(train_file), thread=threads, verbose=2)
    t = time.time()
    if rec["trainer"] == "cpp":
        log(f"training with the C++ trainer ({threads} threads)")
        model = fasttext.train_supervised(**args)
    else:
        tk = dict(rec.get("torch", {}))
        log(f"training with the PyTorch trainer ({tk})")
        model = fasttext.train_supervised_torch(**args, dictionary=str(dictionary_cache) if dictionary_cache else None,
                                                **tk)
    secs = time.time() - t
    model.save_model(str(out / "model.bin"))
    info = {"recipe": rec, "train_file": str(train_file), "train_seconds": round(secs), "threads": threads,
            "labels": len(model.labels), "words": len(model.words), "fasttext_turbo": getattr(fasttext, "__version__", "?"),
            "python": platform.python_version(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "training.json").write_text(json.dumps(info, indent=1) + "\n")
    log(f"trained in {secs:.0f}s: {out / 'model.bin'}")
    return info


def quantize(out: Path, rec: dict, test_file: Path, threads: int, log=print) -> Path:
    """OUT/model.ftz from OUT/model.bin with the recipe's settings (product quantization, no retraining)."""
    q = rec.get("quantize")
    if not q:
        return None
    model = fasttext.load_model(str(Path(out) / "model.bin"))
    model.quantize(input=str(test_file), thread=threads, **q)
    path = Path(out) / "model.ftz"
    model.save_model(str(path))
    log(f"quantized ({q}): {path}")
    return path


def _views(test_file: Path, folder: Path):
    """The held-out lines as full lines, their first 5 words and their first 20 characters."""
    views = {v: Path(folder) / f"check_{v}.txt" for v in ("full", "words5", "chars20")}
    if all(p.exists() for p in views.values()):
        return views
    with open(test_file, encoding="utf-8") as f, open(views["full"], "w", encoding="utf-8") as a, \
            open(views["words5"], "w", encoding="utf-8") as b, open(views["chars20"], "w", encoding="utf-8") as c:
        for line in f:
            lab, _, text = line.rstrip("\n").partition(" ")
            if not text:
                continue
            a.write(f"{lab} {text}\n")
            b.write(f"{lab} {' '.join(text.split()[:5])}\n")
            c.write(f"{lab} {text[:20]}\n")
    return views


def check(out: Path, test_file: Path, data_dir: Path, log=print) -> dict:
    """Quick check of OUT/model.bin (and model.ftz) on the held-out test lines (up to 1,000 per label): P@1 and
    macro F1 over labels, for full lines, 5 words and 20 characters. Writes OUT/check.json."""
    res = {}
    views = _views(test_file, data_dir)
    for name in ("model.bin", "model.ftz"):
        path = Path(out) / name
        if not path.exists():
            continue
        model = fasttext.load_model(str(path))
        r = {}
        for v, p in views.items():
            n, p1, _ = model.test(str(p))
            per = model.test_label(str(p))
            f1 = [x["f1score"] for x in per.values() if x["f1score"] == x["f1score"]]
            r[v] = {"lines": n, "p@1": round(p1, 4), "macro_f1": round(sum(f1) / max(1, len(f1)), 4)}
        res[name] = r
        log(f"{name}: " + " | ".join(f"{v} P@1 {x['p@1']:.4f} F1 {x['macro_f1']:.4f}" for v, x in r.items()))
    (Path(out) / "check.json").write_text(json.dumps(res, indent=1) + "\n")
    return res
