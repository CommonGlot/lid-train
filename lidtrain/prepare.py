"""Train/dev/test files from the GlotLID corpus, as GlotLID's models were trained.

For every label folder (data/<label>/*.txt):
  1. read all source files, collapse whitespace, drop empty and duplicate lines;
  2. shuffle deterministically and hold out `holdout` (15%) of the lines; test and dev are each
     min(max_eval, half the hold-out) lines of it;
  3. the rest is the training pool.
Training lines are then resampled:
  - "upsample" (GlotLID's rule, the default): each label gets max(pool, temperature target at the full corpus
    size) lines, so small labels are upsampled and large ones keep all their lines; with `total` the mixture is
    scaled to that many lines (same shares);
  - "temperature": label l gets N * p_l**alpha / sum(p**alpha) lines (N = pool size or `total`);
  - "unimax": the budget is spread as evenly as possible over the labels, at most `epochs` passes over a pool.

Writes OUT/train.txt (shuffled), OUT/dev.txt, OUT/test.txt and OUT/labels.tsv (label, pool, sampled, dev, test).
The files are identical from run to run: shard lines are sorted before the seeded shuffle and dev/test are written
in label order.
"""
import math
import os
import random
import shutil
import sys
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class PrepareConfig:
    holdout: float = 0.15
    max_eval: int = 1000
    sampling: str = "upsample"  # upsample | temperature | unimax
    alpha: float = 0.3
    epochs: float = 5.0  # unimax only
    total: int = 0  # training lines; 0 = as the sampling rule gives
    max_train_per_label: int = 0
    min_train: int = 1
    caps: Dict[str, int] = field(default_factory=dict)  # source file name -> max unique lines kept
    shards: int = 64
    workers: int = 24
    seed: int = 1


_CFG: Optional[PrepareConfig] = None


def _init(cfg):
    global _CFG
    _CFG = cfg


def label_files(corpus: Path, folders=("data",)) -> Dict[str, List[Path]]:
    files = defaultdict(list)
    for folder in folders:
        root = Path(corpus) / folder
        if not root.is_dir():
            print("skipping missing folder", root, file=sys.stderr)
            continue
        for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            files[label_dir.name] += sorted(label_dir.glob("*.txt"))
    return files


def _new_lines(path: Path, seen: set, caps: Dict[str, int], seed: int) -> List[str]:
    new = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            text = " ".join(line.split())
            if text and text not in seen:
                seen.add(text)
                new.append(text)
    cap = caps.get(path.name)
    if cap is not None and len(new) > cap:
        rng = random.Random(seed ^ zlib.crc32(path.name.encode()))
        new = [new[i] for i in sorted(rng.sample(range(len(new)), cap))]
    return new


def _split(label: str, paths: List[Path]) -> Tuple[List[str], List[str], List[str]]:
    seen, lines = set(), []
    for path in paths:
        lines += _new_lines(path, seen, _CFG.caps, _CFG.seed)
    rng = random.Random(_CFG.seed ^ zlib.crc32(label.encode()))
    rng.shuffle(lines)
    n = len(lines)
    hold = min(round(n * _CFG.holdout), n - 1) if n > 1 else 0
    n_test = min(_CFG.max_eval, math.ceil(hold / 2))
    n_dev = min(_CFG.max_eval, hold - n_test)
    return lines[hold:], lines[n_test:n_test + n_dev], lines[:n_test]


def temperature_targets(pools, total, alpha):
    total_pool = sum(pools.values())
    weights = {l: (n / total_pool) ** alpha for l, n in pools.items()}
    norm = sum(weights.values())
    return {l: max(1, round(total * w / norm)) for l, w in weights.items()}


def upsample_targets(pools, total, alpha):
    full = sum(pools.values())
    temp = temperature_targets(pools, full, alpha)
    targets = {l: max(n, temp[l]) for l, n in pools.items()}
    if total:
        scale = total / sum(targets.values())
        targets = {l: max(1, round(t * scale)) for l, t in targets.items()}
    return targets


def unimax_targets(pools, total, epochs):
    targets, left = {}, total
    order = sorted(pools, key=lambda l: (pools[l], l))
    for i, label in enumerate(order):
        share = left / (len(order) - i)
        targets[label] = max(1, min(round(pools[label] * epochs), round(share)))
        left -= targets[label]
    return targets


def _pass_one(item):
    label, paths = item
    train, dev, test = _split(label, paths)
    return label, len(train), dev, test


def _pass_two(job):
    label, paths, target, out = job
    train, _, _ = _split(label, paths)
    rng = random.Random(_CFG.seed * 7919 ^ zlib.crc32(label.encode()))
    if target <= len(train):
        sample = rng.sample(train, target)
    else:
        sample = train * (target // len(train)) + rng.sample(train, target % len(train))
    by_shard = defaultdict(list)
    for text in sample:
        by_shard[rng.randrange(_CFG.shards)].append("__label__%s %s\n" % (label, text))
    for s, lines in by_shard.items():
        with open(Path(out) / "shards" / ("%03d-%d.txt" % (s, os.getpid())), "a", encoding="utf-8") as f:
            f.writelines(lines)
    return label


def _shard(job):
    """Sorts and shuffles one shard (its parts' order depends on process ids; sorting makes the shuffle
    reproducible) and writes it at its offset in train.txt. Lines are bytes: their sort order is that of the text."""
    s, paths, train, offset, size = job
    lines = []
    for p in paths:
        with open(p, "rb") as f:
            lines += f.readlines()
    lines.sort()
    random.Random("%d-%d" % (_CFG.seed, s)).shuffle(lines)
    data = b"".join(lines)
    if len(data) != size:
        raise RuntimeError(f"shard {s}: {len(data)} bytes, expected {size}")
    with open(train, "r+b") as f:
        f.seek(offset)
        f.write(data)
    for p in paths:
        os.unlink(p)
    return s


def prepare(corpus: Path, out: Path, cfg: PrepareConfig, folders=("data",), log=print) -> Dict[str, int]:
    """Build OUT/{train,dev,test}.txt and OUT/labels.tsv. Returns the number of training lines per label."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = label_files(Path(corpus), folders)
    log(f"labels found: {len(files)}")
    pool_sizes = {}
    with Pool(cfg.workers, _init, (cfg,)) as pool, \
            open(out / "dev.txt", "w", encoding="utf-8") as dev_out, \
            open(out / "test.txt", "w", encoding="utf-8") as test_out:
        # imap (ordered) so dev/test are written in label order, whichever worker finishes first
        for label, n_train, dev, test in pool.imap(_pass_one, sorted(files.items())):
            if n_train < cfg.min_train:
                continue
            pool_sizes[label] = (n_train, len(dev), len(test))
            dev_out.writelines("__label__%s %s\n" % (label, t) for t in dev)
            test_out.writelines("__label__%s %s\n" % (label, t) for t in test)
    pools = {l: v[0] for l, v in pool_sizes.items()}
    total_pool = sum(pools.values())
    if cfg.sampling == "temperature":
        targets = temperature_targets(pools, cfg.total or total_pool, cfg.alpha)
    elif cfg.sampling == "unimax":
        targets = unimax_targets(pools, cfg.total or total_pool, cfg.epochs)
    elif cfg.sampling == "upsample":
        targets = upsample_targets(pools, cfg.total, cfg.alpha)
    else:
        raise ValueError(f"unknown sampling {cfg.sampling!r}")
    if cfg.max_train_per_label:
        targets = {l: min(t, cfg.max_train_per_label) for l, t in targets.items()}
    log(f"train {cfg.sampling}:{cfg.alpha if cfg.sampling != 'unimax' else cfg.epochs} pool lines: {total_pool}, "
        f"sampled lines: {sum(targets.values())}, labels: {len(targets)}")
    shard_dir = out / "shards"
    shutil.rmtree(shard_dir, ignore_errors=True)
    shard_dir.mkdir()
    jobs = sorted(((l, files[l], targets[l], str(out)) for l in pools), key=lambda j: -j[2])
    with Pool(cfg.workers, _init, (cfg,)) as pool:
        for _ in pool.imap_unordered(_pass_two, jobs):
            pass
    # every shard is sorted and shuffled by its own worker and written at its offset in train.txt
    parts = [sorted(shard_dir.glob("%03d-*.txt" % s)) for s in range(cfg.shards)]
    sizes = [sum(p.stat().st_size for p in ps) for ps in parts]
    offsets = [sum(sizes[:s]) for s in range(cfg.shards)]
    with open(out / "train.txt", "wb") as f_out:
        f_out.truncate(sum(sizes))
    shard_jobs = [(s, [str(p) for p in parts[s]], str(out / "train.txt"), offsets[s], sizes[s])
                  for s in range(cfg.shards)]
    with Pool(cfg.workers, _init, (cfg,)) as pool:
        for _ in pool.imap_unordered(_shard, sorted(shard_jobs, key=lambda j: -j[4])):
            pass
    shard_dir.rmdir()
    with open(out / "labels.tsv", "w", encoding="utf-8") as f:
        f.write("label\tpool\tsampled\tdev\ttest\n")
        for label in sorted(targets):
            n_train, n_dev, n_test = pool_sizes[label]
            f.write("%s\t%d\t%d\t%d\t%d\n" % (label, n_train, targets[label], n_dev, n_test))
    return targets
