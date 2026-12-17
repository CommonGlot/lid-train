"""lid-train: train a GlotLID model end to end from the Hugging Face corpus.

    lid-train run --recipe glotlid-v4-gpu --work /data/lid --name v5        # download, prepare, train, quantize, check
    lid-train run --recipe glotlid-v4-small-cpu --work /data/lid --name v5-small --revision a212f9e
    lid-train run --recipe glotlid-v4-gpu --work /data/lid --name v5-60m --set prepare.total=60000000 --set epoch=1
    lid-train recipes                                                        # list the recipes

Layout under --work (one corpus download and one prepared data set serve every run that shares them):
    corpus/<commit>/                      data/ of cis-lmu/glotlid-corpus at that commit, corpus.json
    data/<commit[:7]>-<prepare hash>/     train.txt, dev.txt, test.txt, labels.tsv, prepare.json
    runs/<name>/                          model.bin, model.ftz, training.json, check.json, run.json

Every step is skipped when its output exists, so an interrupted run continues with `run` again; --force STEP redoes a
step (and the ones after it). Evaluate the models with CommonGlot/lid-eval.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from . import download as dl
from .prepare import PrepareConfig, prepare
from .recipes import RECIPES, recipe

STEPS = ["download", "prepare", "train", "quantize", "check"]


def corpus_fingerprint(corpus: Path) -> str:
    """Identifies a local corpus folder (one without corpus.json) by its files: path, size and modification time of
    every data/LABEL/*.txt. Two different folders never share prepared training data."""
    h = hashlib.sha1()
    for f in sorted((corpus / "data").glob("*/*.txt")):
        st = f.stat()
        h.update(f"{f.relative_to(corpus)}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:8]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _cpus():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _version():
    try:
        from importlib.metadata import version

        return version("fasttext-turbo")
    except Exception:
        return "unknown"


def run(a):
    rec = recipe(a.recipe, a.set)
    work = Path(a.work)
    out = work / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    threads = a.threads or _cpus()
    force = STEPS[STEPS.index(a.force):] if a.force else []

    # corpus
    if a.corpus_dir:
        corpus = Path(a.corpus_dir)
        commit = json.loads((corpus / "corpus.json").read_text())["commit"] if (corpus / "corpus.json").exists() \
            else "local-" + corpus_fingerprint(corpus)
    else:
        corpus = dl.download(work, a.revision, workers=a.download_workers, log=log)
        commit = json.loads((corpus / "corpus.json").read_text())["commit"]

    # training data
    pcfg = PrepareConfig(**{**rec["prepare"], "workers": min(threads, a.prepare_workers or threads)})
    pkey = {k: v for k, v in asdict(pcfg).items() if k not in ("workers",)}
    pkey["shuffle"] = "per-shard"  # each shard shuffled with its own seed (prepare._shard)
    phash = hashlib.sha1(json.dumps(pkey, sort_keys=True).encode()).hexdigest()[:8]
    data = work / "data" / f"{commit if commit.startswith('local-') else commit[:7]}-{phash}"
    if "prepare" in force or not (data / "prepare.json").exists():
        log(f"preparing training data in {data}")
        t = time.time()
        targets = prepare(corpus, data, pcfg, log=log)
        (data / "prepare.json").write_text(json.dumps({"corpus": str(corpus), "commit": commit, "config": pkey,
                                                       "labels": len(targets), "train_lines": sum(targets.values()),
                                                       "seconds": round(time.time() - t)}, indent=1) + "\n")
    else:
        log(f"training data already prepared: {data}")

    # train
    if "train" in force or not (out / "model.bin").exists():
        from .steps import train

        cache = data / f"dictionary-{hashlib.sha1(json.dumps(rec['args'], sort_keys=True).encode()).hexdigest()[:8]}.bin"
        train(data / "train.txt", rec, out, threads, dictionary_cache=cache if rec["trainer"] == "torch" else None,
              log=log)
    else:
        log(f"model already trained: {out / 'model.bin'}")

    # quantize
    if not a.no_quantize and ("quantize" in force or not (out / "model.ftz").exists()):
        from .steps import quantize

        quantize(out, rec, data / "test.txt", threads, log=log)

    # quick check
    if not a.no_check and ("check" in force or not (out / "check.json").exists()):
        from .steps import check

        check(out, data / "test.txt", data, log=log, threads=threads)

    summary = {"name": a.name, "recipe": rec, "corpus": {"repo": dl.REPO, "commit": commit},
               "data": str(data), "fasttext_turbo": _version(), "files": sorted(p.name for p in out.iterdir())}
    (out / "run.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(f"done: {out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="lid-train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="download, prepare, train, quantize and check")
    r.add_argument("--recipe", default="glotlid-v4-gpu", choices=sorted(RECIPES))
    r.add_argument("--work", required=True, help="working folder (corpus, prepared data, runs)")
    r.add_argument("--name", required=True, help="run name (folder under WORK/runs)")
    r.add_argument("--revision", default="main", help="corpus branch, tag or commit (default main)")
    r.add_argument("--corpus-dir", help="use this local copy of the corpus (with data/) instead of downloading")
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a recipe field: epoch=1, prepare.total=60000000, torch.device=cuda:all, ...")
    r.add_argument("--threads", type=int, default=0, help="CPU threads (default: all usable)")
    r.add_argument("--prepare-workers", type=int, default=0, help="processes for prepare (default: --threads)")
    r.add_argument("--download-workers", type=int, default=8)
    r.add_argument("--force", choices=STEPS[1:], help="redo this step and the ones after it")
    r.add_argument("--no-quantize", action="store_true")
    r.add_argument("--no-check", action="store_true")
    sub.add_parser("recipes", help="list the recipes")
    a = p.parse_args(argv)
    if a.cmd == "recipes":
        from . import recipes as rmod

        print(rmod.__doc__)
        for name, rec in RECIPES.items():
            print(f"{name}: trainer {rec['trainer']}, prepare {rec['prepare']}, args {json.dumps(rec['args'])}"
                  + (f", torch {rec['torch']}" if "torch" in rec else ""))
        return 0
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
