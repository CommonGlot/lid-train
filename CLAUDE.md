# lid-train — notes for agents

End-to-end GlotLID training from the Hugging Face corpus: `lidtrain/download.py` (pinned corpus commit),
`lidtrain/prepare.py` (GlotLID's splits and upsampling; same lines as ByteFast recipes/lid/prepare.py, deterministic
files), `lidtrain/recipes.py`, `lidtrain/steps.py` (train with fastText-turbo C++ or PyTorch, quantize, quick
held-out check), `lidtrain/cli.py` (`lid-train run`). Full evaluation lives in CommonGlot/lid-eval.

Rules:
- Commit only as glot-builder <commonglot@gmail.com> (`git -c user.name=glot-builder -c user.email=commonglot@gmail.com commit`),
  no AI attribution lines; `main` only; at most 50 files per commit.
- Never write tokens to files; the corpus download reads HF_TOKEN or the `hf auth login` token.
- A recipe change that affects models needs evidence (a paired comparison) recorded in the commit message.
- Keep prepare.py's output equal to ByteFast's (the test checks it when BYTEFAST_PREPARE is set).
- Heavy CI runs by hand only (workflow_dispatch).
