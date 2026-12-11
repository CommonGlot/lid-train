# lid-train

Train a GlotLID language identification model end to end. The only input is the
[GlotLID corpus](https://huggingface.co/datasets/cis-lmu/glotlid-corpus) on Hugging Face; the output is a
fastText model (`.bin` and quantized `.ftz`) that loads in [fastText-turbo](https://github.com/CommonGlot/fastText-turbo)
and original fastText. Evaluate it with [lid-eval](https://github.com/CommonGlot/lid-eval).

```bash
pip install "lid-train[torch] @ git+https://github.com/CommonGlot/lid-train.git"   # [torch]: GPU training (glotlid-v4-gpu)
hf auth login                      # the corpus is gated: accept its terms on Hugging Face first
lid-train run --recipe glotlid-v4-gpu --work /data/lid --name my-v4
```

`run` does, skipping what is already done (an interrupted run continues where it stopped):

1. **download** `data/` of the corpus at a pinned commit (`--revision`, default `main`) to `WORK/corpus/<commit>/`;
2. **prepare** the training data as GlotLID's models were trained: per label, whitespace-collapsed unique lines,
   15% held out (dev and test, up to 1,000 lines per label each), training lines resampled with GlotLID's
   upsampling (alpha 0.5),
   identical files on every run;
3. **train** with the recipe's trainer (fastText-turbo's C++ trainer or its PyTorch trainer);
4. **quantize** to `model.ftz`;
5. **check** the model on the held-out lines (P@1 and macro F1 on full lines, 5 words and 20 characters).

Outputs in `WORK/runs/<name>/`: `model.bin`, `model.ftz`, `training.json` (recipe, times), `check.json`, `run.json`
(corpus commit, data folder, fastText-turbo version).

## Recipes

`lid-train recipes` lists them; any field can be overridden with `--set` (`epoch=1`, `prepare.total=60000000`,
`torch.device=cuda` (one GPU), `crop=["char:0.15:5:40"]`).

| Recipe | Trainer | What |
|---|---|---|
| `glotlid-v4-gpu` | PyTorch, all GPUs (one is fine) | GlotLID v4 (`model_v4.bin`) |
| `glotlid-v4-cpu` | C++, CPU | GlotLID v4 without a GPU (same data and arguments) |
| `glotlid-v4-small-cpu` | C++, CPU | GlotLID v4 small (`model_v4_small.bin`) |

## Notes

- Tests: `pytest tests`.
