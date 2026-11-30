# lid-train

Train a GlotLID language identification model end to end. The only input is the
[GlotLID corpus](https://huggingface.co/datasets/cis-lmu/glotlid-corpus) on Hugging Face; the output is a
fastText model (`.bin` and quantized `.ftz`) that loads in [fastText-turbo](https://github.com/CommonGlot/fastText-turbo)
and original fastText. Evaluate it with [lid-eval](https://github.com/CommonGlot/lid-eval).

```bash
pip install "lid-train @ git+https://github.com/CommonGlot/lid-train.git"      # add [torch] for GPU training
hf auth login                      # the corpus is gated: accept its terms on Hugging Face first
lid-train run --recipe glotlid-v4 --work /data/lid --name my-v4
```

`run` does, skipping what is already done (an interrupted run continues where it stopped):

1. **download** `data/` of the corpus at a pinned commit (`--revision`, default `main`) to `WORK/corpus/<commit>/`;
2. **prepare** the training data as GlotLID's models were trained: per label, whitespace-collapsed unique lines,
   15% held out (dev and test, up to 1,000 lines per label each), training lines resampled with GlotLID's
   upsampling (alpha 0.3) — the same lines as the script that built GlotLID v4's data, and identical files on
   every run;
3. **train** with the recipe's trainer (fastText-turbo's C++ trainer or its PyTorch trainer);
4. **quantize** to `model.ftz`;
5. **check** the model on the held-out lines (P@1 and macro F1 on full lines, 5 words and 20 characters).

Outputs in `WORK/runs/<name>/`: `model.bin`, `model.ftz`, `training.json` (recipe, times), `check.json`, `run.json`
(corpus commit, data folder, fastText-turbo version).

## Recipes

`lid-train recipes` lists them; any field can be overridden with `--set` (`epoch=1`, `prepare.total=60000000`,
`torch.device=cuda:all`, `crop=["char:0.15:5:40"]`).

| Recipe | Trainer | What |
|---|---|---|
| `glotlid-v4` | C++ | GlotLID v4: softmax, dim 96, 2 epochs, lr 0.8, char n-grams 2–5, 2M buckets, minCount 20000, crop 0.15 (5–40 chars), normalization 0.15 |
| `glotlid-v4-small` | C++ | GlotLID v4 small: as v4 with hierarchical softmax, dim 16, 10 epochs |
| `glotlid-v4-crop` | C++ | v4 with the crop mixture that won GlotLID's crop ablation (char 0.30 10–40 + word 0.10 2–5) |
| `glotlid-torch` | PyTorch, 1 GPU | v4-crop with Adagrad (lr 1.0, batch 4096) |
| `glotlid-torch-4gpu` | PyTorch, all GPUs | as `glotlid-torch`, local SGD over every GPU |

On 60M lines of the corpus (2 epochs, held-out lines), the PyTorch trainer matched or beat the C++ trainer
(20 characters: P@1 0.935 against 0.926), and on 4 T4 GPUs it finished in 12 minutes against 69 for the C++
trainer on 24 threads.

## Notes

- The corpus' licenses allow research use only; keep the prepared data on the machine where the corpus is.
- Disk: the corpus is ~43 GB; the full prepared training file ~70 GB.
- Tests: `pytest tests` (set `BYTEFAST_PREPARE` to ByteFast's `recipes/lid/prepare.py` to also check that the
  prepared lines equal ByteFast's).
