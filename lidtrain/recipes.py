"""Training recipes. A recipe fixes how the training data is sampled, which trainer is used and its arguments, and
how the model is quantized. Any field can be overridden on the command line (--set key=value).

glotlid-v4-gpu        GlotLID v4 (model_v4.bin): fastText-turbo's PyTorch trainer on every GPU (one GPU: --set
                      torch.device=cuda), the whole corpus upsampled with alpha 0.5, softmax, dim 96, 2 epochs,
                      Adagrad lr 1.0, char n-grams 2-5, 2M buckets, minCount 20000, crops char 0.45 (10-40) +
                      word 0.15 (2-5), normalization 0.15.
glotlid-v4-cpu        glotlid-v4-gpu without a GPU: the same data and arguments on fastText-turbo's C++ trainer
                      (all CPU threads, SGD lr 0.8).
glotlid-v4-small-cpu  GlotLID v4 small (model_v4_small.bin): the C++ trainer, the same data and crops, hierarchical
                      softmax, dim 16, 10 epochs, lr 0.8.
"""
import copy
import json

_ARGS = dict(loss="softmax", dim=96, epoch=2, lr=0.8, minn=2, maxn=5, wordNgrams=1, bucket=2000000,
             minCount=20000, minCountLabel=0, crop=["char:0.45:10:40", "word:0.15:2:5"], norm_prob=0.15, seed=0)
_PREPARE = {"sampling": "upsample", "alpha": 0.5, "total": 0}

RECIPES = {
    "glotlid-v4-gpu": {
        "prepare": dict(_PREPARE),
        "trainer": "torch",
        "args": dict(_ARGS, lr=1.0),
        "torch": {"optimizer": "adagrad", "batch_size": 4096, "device": "cuda:all"},
        "quantize": {"qnorm": True, "dsub": 2},
    },
    "glotlid-v4-cpu": {
        "prepare": dict(_PREPARE),
        "trainer": "cpp",
        "args": dict(_ARGS),
        "quantize": {"qnorm": True, "dsub": 2},
    },
    "glotlid-v4-small-cpu": {
        "prepare": dict(_PREPARE),
        "trainer": "cpp",
        "args": dict(_ARGS, loss="hs", dim=16, epoch=10),
        "quantize": {"qnorm": True, "dsub": 1},
    },
}


def _value(text: str):
    """--set values: JSON when it parses (numbers, true/false, lists), otherwise the string."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def recipe(name: str, overrides=()) -> dict:
    """The recipe `name` with overrides "section.key=value" or "key=value" (= args.key) applied."""
    if name not in RECIPES:
        raise SystemExit(f"unknown recipe {name!r}; known: {', '.join(RECIPES)}")
    r = copy.deepcopy(RECIPES[name])
    r["name"] = name
    for o in overrides:
        key, _, val = o.partition("=")
        if not _:
            raise SystemExit(f"--set needs key=value, got {o!r}")
        section, _, k = key.rpartition(".")
        section = section or "args"
        if section not in ("prepare", "args", "torch", "quantize"):
            raise SystemExit(f"--set {o}: section must be prepare, args, torch or quantize")
        if val == "null":
            r.setdefault(section, {}).pop(k, None)
        else:
            r.setdefault(section, {})[k] = _value(val)
    if r["trainer"] not in ("cpp", "torch"):
        raise SystemExit("trainer must be cpp or torch")
    return r
