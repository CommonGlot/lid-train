"""Tests on a small synthetic corpus in the GlotLID layout (data/<label>/*.txt)."""
import collections
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from lidtrain.cli import main
from lidtrain.prepare import PrepareConfig, prepare

VOCAB = {
    "eng_Latn": "the of and to in is was for that with as his on be at by had are but from".split(),
    "fra_Latn": "le de et la les des en un une du dans est que pour qui pas sur au avec par".split(),
    "deu_Latn": "der die und das ist nicht ein zu den mit von sich des auf eine dem auch es".split(),
    "rus_Cyrl": "и в не на что он с как это по но его к из за то".split(),
    "tiny_Latn": "xa xe xi xo xu".split(),
}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    rng = random.Random(3)
    sizes = {"eng_Latn": 4000, "fra_Latn": 2500, "deu_Latn": 1500, "rus_Cyrl": 800, "tiny_Latn": 30}
    for label, words in VOCAB.items():
        d = root / "data" / label
        d.mkdir(parents=True)
        for src in ("a", "b"):
            with open(d / f"{label}_{src}.txt", "w", encoding="utf-8") as f:
                for _ in range(sizes[label] // 2):
                    f.write("  ".join(rng.choice(words) for _ in range(rng.randint(2, 15))) + "\n")
                f.write("\n")  # empty lines are dropped
    (root / "corpus.json").write_text(json.dumps({"commit": "synthetic0000"}))
    return root


def _read(p):
    return Path(p).read_bytes()


def test_prepare_deterministic_and_upsampled(corpus, tmp_path):
    cfg = PrepareConfig(workers=2, shards=8)
    t1 = prepare(corpus, tmp_path / "a", cfg, log=lambda *a: None)
    prepare(corpus, tmp_path / "b", PrepareConfig(workers=3, shards=8), log=lambda *a: None)
    for f in ("train.txt", "dev.txt", "test.txt", "labels.tsv"):
        assert _read(tmp_path / "a" / f) == _read(tmp_path / "b" / f), f
    rows = [l.split("\t") for l in (tmp_path / "a" / "labels.tsv").read_text().splitlines()[1:]]
    pool = {r[0]: int(r[1]) for r in rows}
    sampled = {r[0]: int(r[2]) for r in rows}
    assert sampled == t1
    assert sampled["tiny_Latn"] > pool["tiny_Latn"]  # small labels are upsampled
    assert sampled["eng_Latn"] == pool["eng_Latn"]  # large ones keep all their lines
    train = (tmp_path / "a" / "train.txt").read_text().splitlines()
    assert len(train) == sum(sampled.values())
    assert all(l.startswith("__label__") for l in train)


BYTEFAST = os.environ.get("BYTEFAST_PREPARE")


@pytest.mark.skipif(not BYTEFAST, reason="set BYTEFAST_PREPARE=path/to/ByteFast/recipes/lid/prepare.py")
def test_same_lines_as_bytefast(corpus, tmp_path):
    for kw, extra in (({}, []), ({"total": 5000}, ["--total", "5000"])):
        prepare(corpus, tmp_path / "ours", PrepareConfig(workers=2, **kw), log=lambda *a: None)
        subprocess.run([sys.executable, BYTEFAST, "--corpus", str(corpus), "--out", str(tmp_path / "bf"),
                        "--sampling", "upsample", "--alpha", "0.3", "--workers", "2"] + extra,
                       check=True, capture_output=True)
        for f in ("train.txt", "dev.txt", "test.txt"):
            ours = collections.Counter((tmp_path / "ours" / f).read_text().splitlines())
            theirs = collections.Counter((tmp_path / "bf" / f).read_text().splitlines())
            assert ours == theirs, f
        assert (tmp_path / "ours" / "labels.tsv").read_text() == (tmp_path / "bf" / "labels.tsv").read_text()


def _small(*extra):
    return ["--set", "dim=16", "--set", "bucket=20000", "--set", "minCount=1", "--set", "epoch=3",
            "--set", "lr=0.5", "--threads", "2"] + list(extra)


def test_run_cpp_end_to_end(corpus, tmp_path):
    work = tmp_path / "work"
    main(["run", "--recipe", "glotlid-v4", "--work", str(work), "--name", "t", "--corpus-dir", str(corpus)] + _small())
    out = work / "runs" / "t"
    for f in ("model.bin", "model.ftz", "training.json", "check.json", "run.json"):
        assert (out / f).exists(), f
    check = json.loads((out / "check.json").read_text())
    assert check["model.bin"]["full"]["p@1"] > 0.9
    assert json.loads((out / "run.json").read_text())["corpus"]["commit"] == "synthetic0000"
    # a second run skips every finished step and keeps the model
    before = (out / "model.bin").stat().st_mtime
    main(["run", "--recipe", "glotlid-v4", "--work", str(work), "--name", "t", "--corpus-dir", str(corpus)] + _small())
    assert (out / "model.bin").stat().st_mtime == before


def test_run_torch_end_to_end(corpus, tmp_path):
    pytest.importorskip("torch", reason="PyTorch not installed")
    work = tmp_path / "work"
    main(["run", "--recipe", "glotlid-torch", "--work", str(work), "--name", "t", "--corpus-dir", str(corpus),
          "--set", "torch.device=cpu", "--set", "torch.batch_size=64", "--no-quantize"] + _small())
    out = work / "runs" / "t"
    check = json.loads((out / "check.json").read_text())
    assert check["model.bin"]["full"]["p@1"] > 0.9
    assert list((work / "data").glob("*/dictionary-*.bin"))  # the dictionary cache was written


def test_local_corpus_fingerprint(tmp_path):
    from lidtrain.cli import corpus_fingerprint
    for name in ("a", "b"):
        (tmp_path / name / "data" / "eng_Latn").mkdir(parents=True)
        (tmp_path / name / "data" / "eng_Latn" / "eng_Latn_x.txt").write_text("one\\n")
    (tmp_path / "b" / "data" / "eng_Latn" / "eng_Latn_y.txt").write_text("two\\n")
    fa, fb = corpus_fingerprint(tmp_path / "a"), corpus_fingerprint(tmp_path / "b")
    assert fa != fb and fa == corpus_fingerprint(tmp_path / "a")
