# MyMickiewicz training

Training language models on the works of Adam Mickiewicz, using the dataset from [`data-preprocessor`](https://github.com/mymickiewicz/data-preprocessor).

| Folder      | Step                                                         | Status |
| ----------- | ------------------------------------------------------------ | ------ |
| `tiny-gpt/` | 1. A tiny character-level GPT trained from scratch (nanoGPT) | WIP    |
|             | 2. Fine-tuning a Polish LLM (Bielik, QLoRA)                  | TODO   |
|             | Meter & rhyme evaluator, to score every model                | TODO   |

## Setup

Requires Python 3.12 and an NVIDIA GPU (developed on an RTX 3090, 24 GB).

```sh
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt # PyTorch with CUDA 12.8
```

Check that PyTorch sees the GPU:

```sh
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Step 1: tiny GPT (`tiny-gpt/`)

A copy of [nanoGPT](https://github.com/karpathy/nanoGPT) (`model.py`, `train.py`, `sample.py`, `configurator.py`, MIT license in [`tiny-gpt/LICENSE`](tiny-gpt/LICENSE)), plus:

- `data/mymickiewicz_char/prepare.py`: turns `train.txt` / `val.txt` into `train.bin`, `val.bin` and `meta.pkl`. Downloads them from the [data-preprocessor v1.0.0 release](https://github.com/mymickiewicz/data-preprocessor/releases/tag/v1.0.0) if they're not there. Every character is a token (97), plus `<|endoftext|>` as one token between works
- `config/train_mymickiewicz_char.py`: the `shakespeare_char` setup (~10M parameters, 6 layers, 384 dim, 256 characters of context), since the corpus is about the size of tiny-shakespeare

Run everything from `tiny-gpt/`:

```sh
cd tiny-gpt
python data/mymickiewicz_char/prepare.py
python train.py config/train_mymickiewicz_char.py
python sample.py --out_dir=out-mymickiewicz-char
```

Any setting can be overridden on the command line, e.g. `python train.py config/train_mymickiewicz_char.py --dropout=0.3 --max_iters=3000`.

The validation set is made of **whole works** held out by data-preprocessor (Grażyna, Pan Tadeusz book 12, a few ballads and sonnets), so the validation loss shows how well the model writes text it has never seen. When it stops falling while the training loss keeps going down, the model is overfitting: memorizing the training text.

## Data

The texts come from [Wolne Lektury](https://wolnelektury.pl) and are in the public domain. **Książka pochodzi z serwisu [Wolne Lektury](https://wolnelektury.pl).** Credits for every work are in `ATTRIBUTION.md`, attached to the [data-preprocessor releases](https://github.com/mymickiewicz/data-preprocessor/releases/latest). The data isn't stored in this repo.

## License

[GPL-3.0](LICENSE). The nanoGPT files in `tiny-gpt/` are © Andrej Karpathy, under the [MIT license](tiny-gpt/LICENSE).
