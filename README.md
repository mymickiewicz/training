# MyMickiewicz training

Training language models on the works of Adam Mickiewicz, using the dataset from [`data-preprocessor`](https://github.com/mymickiewicz/data-preprocessor).

| Folder      | Step                                                         | Status                                 |
| ----------- | ------------------------------------------------------------ | -------------------------------------- |
| `tiny-gpt/` | 1. A tiny character-level GPT trained from scratch (nanoGPT) | First run done ([results](#first-run)) |
|             | 2. Fine-tuning a Polish LLM (Bielik, QLoRA)                  | TODO                                   |
|             | Meter & rhyme evaluator, to score every model                | TODO                                   |

See [what's next](#whats-next).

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

### First run

The default config (10.7M parameters, dropout 0.2, 5000 iterations) on an RTX 3090: ~38 ms per iteration, a few minutes in total.

| Step      | Train loss | Val loss  | Note                                              |
| --------- | ---------- | --------- | ------------------------------------------------- |
| 0         | 4.70       | 4.71      | Random guessing: ln(98) ≈ 4.58                    |
| 500       | 2.02       | 2.04      | Words and line lengths start to appear            |
| 2000      | 1.29       | **1.59**  | Best val loss, the saved checkpoint               |
| 2250–5000 | lower      | > 1.59    | No later evaluation beat step 2000: overfitting   |

A val loss of 1.59 means the model is, on average, about as unsure as choosing between ~5 characters (e^1.59 ≈ 4.9), down from 98 at the start. The gap between train and val loss (1.29 vs 1.59) is the part it memorized rather than learned.

`python sample.py --out_dir=out-mymickiewicz-char --start="Litwo! Ojczyzno moja!"`:

```
Litwo! Ojczyzno moja! gdybym do mnie twoja strony
Albo rozciągnął się rozpacząc w obłoki spuszcza;
Jak to ojczyzna, gdy z kmitami razy
Osłabna tego ze drzwiach, w głąb ciemność nie zwyczajem,
Słychać ich głów jego na zabawę obławę
Rozmawiał się na karty, w każdej wieczności, małżonki.
```

```
Czy ty księdza miejsca głupie, nie potrzeba skargi,
Jeżeli czym łańcuch oszukał swe rozbawiał dla dzieciństwa,
I kto by śmiała głowa z dawna jej ocierał,
Podniósłszy z daleka, z czekał cudowania,
A wyciągnął pałac, wbiegła się z grobowca
I rzekła: «Tu mnie najpiękniejszość wytężen
```

What it learned from 1 MB of text, starting from nothing: verse-length lines with a capital letter and punctuation at the ends, stanzas, `«»` dialogue, mostly real Polish words with correct diacritics, and his vocabulary (*ojczyzna*, *obłoki*, *grobowiec*, *wieczność*). What it didn't: meaning, grammar beyond a few words, meter and rhyme. That's expected for a model this size on this little data, and it's what step 2 is for.

## What's next

**Step 1 experiments** (each run takes minutes, so try a lot):

- [ ] Save the training log, e.g. `python train.py config/train_mymickiewicz_char.py | tee out-mymickiewicz-char/log.txt` (nanoGPT only prints it), to plot the train vs val loss curves
- [ ] Stop earlier: `--max_iters=2500 --lr_decay_iters=2500`, since nothing after step 2000 helped
- [ ] Fight overfitting: `--dropout=0.3`, or a smaller model (`--n_layer=4 --n_embd=256`)
- [ ] Context length: `--block_size=512` (a few more verse lines of context)
- [ ] Sampling: `--temperature=0.8` (safer) vs `1.2` (wilder), `--top_k`
- [ ] Train a BPE tokenizer on the corpus and compare with character-level

**Meter & rhyme evaluator**: a Python script that counts syllables per line, checks the 13-syllable line (7+6) of Pan Tadeusz and paired rhymes (AABB). Run it on the original text as the baseline, then on every model's samples, to turn "it sounds kind of like him" into a number.

**Step 2: fine-tune a Polish LLM**: [Bielik](https://huggingface.co/speakleash) (base, not instruct) with QLoRA (Unsloth or PEFT + TRL) on `train.jsonl`, then compare it with the tiny GPT on the same prompts and with the evaluator.

## Data

The texts come from [Wolne Lektury](https://wolnelektury.pl) and are in the public domain. **Książka pochodzi z serwisu [Wolne Lektury](https://wolnelektury.pl).** Credits for every work are in `ATTRIBUTION.md`, attached to the [data-preprocessor releases](https://github.com/mymickiewicz/data-preprocessor/releases/latest). The data isn't stored in this repo.

## License

[GPL-3.0](LICENSE). The nanoGPT files in `tiny-gpt/` are © Andrej Karpathy, under the [MIT license](tiny-gpt/LICENSE).
