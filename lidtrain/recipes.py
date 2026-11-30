"""Training recipes. A recipe fixes how the training data is sampled, which trainer is used and its arguments, and
how the model is quantized. Any field can be overridden on the command line (--set key=value).

glotlid-v4        GlotLID v4 (model_v4.bin): fastText-turbo's C++ trainer on the whole corpus with GlotLID's
                  upsampling, softmax, dim 96, 2 epochs, char n-grams 2-5, 2M buckets, minCount 20000,
                  crop 0.15 (5-40 chars), normalization 0.15.
glotlid-v4-small  GlotLID v4 small (model_v4_small.bin): as v4 with hierarchical softmax, dim 16, 10 epochs.
glotlid-v4-crop   v4 with the crop mixture that won GlotLID's crop ablation (char 0.30 10-40 + word 0.10 2-5).
glotlid-torch     glotlid-v4-crop trained with fastText-turbo's PyTorch trainer (Adagrad, lr 1.0, batch 4096, one
                  GPU); on 60M lines it matched or beat the C++ trainer, most on short text.
glotlid-torch-4gpu  glotlid-torch on every GPU (local SGD); about 6x faster than the C++ trainer on 60M lines.
"""
import copy
import json

_V4_ARGS = dict(loss="softmax", dim=96, epoch=2, lr=0.8, minn=2, maxn=5, wordNgrams=1, bucket=2000000,
                minCount=20000, minCountLabel=0, crop_prob=0.15, crop_min=5, crop_max=40, crop_unit="char",
                norm_prob=0.15, seed=0)
_CROP_MIX = ["char:0.30:10:40", "word:0.10:2:5"]

RECIPES = {
    "glotlid-v4": {
        "prepare": {"sampling": "upsample", "alpha": 0.3, "total": 0},
        "trainer": "cpp",
        "args": dict(_V4_ARGS),
        "quantize": {"qnorm": True, "dsub": 2},
    },
    "glotlid-v4-small": {
        "prepare": {"sampling": "upsample", "alpha": 0.3, "total": 0},
        "trainer": "cpp",
        "args": dict(_V4_ARGS, loss="hs", dim=16, epoch=10),
        "quantize": {"qnorm": True, "dsub": 1},
    },
    "glotlid-v4-crop": {
        "prepare": {"sampling": "upsample", "alpha": 0.3, "total": 0},
        "trainer": "cpp",
        "args": {**{k: v for k, v in _V4_ARGS.items() if not k.startswith("crop_")}, "crop": _CROP_MIX},
        "quantize": {"qnorm": True, "dsub": 2},
    },
    "glotlid-torch": {
        "prepare": {"sampling": "upsample", "alpha": 0.3, "total": 0},
        "trainer": "torch",
        "args": {**{k: v for k, v in _V4_ARGS.items() if not k.startswith("crop_")}, "crop": _CROP_MIX, "lr": 1.0},
        "torch": {"optimizer": "adagrad", "batch_size": 4096, "device": "cuda"},
        "quantize": {"qnorm": True, "dsub": 2},
    },
}
RECIPES["glotlid-torch-4gpu"] = copy.deepcopy(RECIPES["glotlid-torch"])
RECIPES["glotlid-torch-4gpu"]["torch"]["device"] = "cuda:all"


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
