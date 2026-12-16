# MyMickiewicz training

Training language models on the works of Adam Mickiewicz, using the dataset from [`data-preprocessor`](https://github.com/mymickiewicz/data-preprocessor).

| Folder       | Step                                                         | Status                                      |
| ------------ | ------------------------------------------------------------ | ------------------------------------------- |
| `tiny-gpt/`  | 1. A tiny character-level GPT trained from scratch (nanoGPT) | Done ([results](#step-1-results))           |
| `evaluator/` | Meter & rhyme evaluator, to score every model                | Done ([how it works](#meter--rhyme-evaluator)) |
| `fine-tune/` | 2. Bielik fine-tuned into a chat with Mickiewicz, in LM Studio | Done ([results](#step-2-results))           |

**To talk to the result** by voice, with his animated portrait, use [`chat`](https://github.com/mymickiewicz/chat).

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

| File                                 | What it does                                                                                                                                                                                                                                       |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data/mymickiewicz_char/prepare.py`  | Turns `train.txt` / `val.txt` into `train.bin`, `val.bin` and `meta.pkl`, downloading them from the [data-preprocessor v1.0.0 release](https://github.com/mymickiewicz/data-preprocessor/releases/tag/v1.0.0) if needed. Every character is a token (97), plus `<\|endoftext\|>` as one token between works |
| `data/mymickiewicz_bpe/prepare.py`   | The same data with a BPE tokenizer trained on the corpus (1024 tokens, ~2.2 characters per token)                                                                                                                                                 |
| `config/train_mymickiewicz_char.py`  | The `shakespeare_char` setup (10.7M parameters, 6 layers, 384 dim, 256 characters of context), since the corpus is about the size of tiny-shakespeare                                                                                            |
| `experiments.py`                     | Trains every experiment in its `RUNS` list one after another, best checkpoint to `out/<name>/`, log to `runs/<name>.log`                                                                                                                         |
| `plot_runs.py`                       | Plots the loss curves from `runs/*.log` to `runs/loss.png` (per character, so BPE is comparable)                                                                                                                                                 |
| `generate.py`                        | Writes samples of a trained model to a file (works for char and BPE models)                                                                                                                                                                       |
| `compare.py`                         | Generates samples from every model in `out/` and scores them with the evaluator, next to Mickiewicz's own text, into `runs/results.md`                                                                                                           |

Run everything from `tiny-gpt/`:

```sh
cd tiny-gpt
python data/mymickiewicz_char/prepare.py
python data/mymickiewicz_bpe/prepare.py              # only for the bpe run
python train.py config/train_mymickiewicz_char.py    # one run, or:
python experiments.py                                # all experiments (~45 min)
python plot_runs.py
python compare.py
python sample.py --out_dir=out/dropout-0.3 --start="Litwo! Ojczyzno moja!"
```

Any setting can be overridden on the command line, e.g. `python train.py config/train_mymickiewicz_char.py --dropout=0.3 --max_iters=3000`.

The validation set is made of **whole works** held out by data-preprocessor (Grażyna, Pan Tadeusz book 12, a few ballads and sonnets), so the validation loss shows how well the model writes text it has never seen. When it stops falling while the training loss keeps going down, the model is overfitting: memorizing the training text.

### Step 1 results

#### First run

The default config on an RTX 3090: ~38 ms per iteration, a few minutes for 5000 iterations. The loss went from 4.70 (random guessing: ln(98) ≈ 4.58) to a best val loss of **1.59** at step 2000; after that, the training loss kept falling but the val loss rose. A val loss of 1.59 means the model is, on average, about as unsure as choosing between ~5 characters (e^1.59 ≈ 4.9).

```
Litwo! Ojczyzno moja! gdybym do mnie twoja strony
Albo rozciągnął się rozpacząc w obłoki spuszcza;
Jak to ojczyzna, gdy z kmitami razy
Osłabna tego ze drzwiach, w głąb ciemność nie zwyczajem,
Słychać ich głów jego na zabawę obławę
Rozmawiał się na karty, w każdej wieczności, małżonki.
```

#### Experiments

7 runs with `experiments.py` (~45 minutes in total), logs in [`tiny-gpt/runs/`](tiny-gpt/runs/). Losses are per character; the best checkpoint of each run is the one that's kept.

| Run           | Change from the default                      | Parameters | Best val loss    | Val loss at the end |
| ------------- | -------------------------------------------- | ---------- | ---------------- | ------------------- |
| `dropout-0.3` | `--dropout=0.3`                              | 10.7M      | **1.568** (3500) | 1.586               |
| `small`       | 4 layers, 256 dim                            | 3.2M       | 1.576 (4750)     | 1.576               |
| `short`       | 2500 iterations (the lr decays sooner)       | 10.7M      | 1.582 (2250)     | 1.582               |
| `context-512` | 512 characters of context                    | 10.7M      | 1.588 (2500)     | 1.697               |
| `baseline`    | none                                         | 10.7M      | 1.596 (2000)     | 1.753               |
| `big`         | 8 layers, 512 dim, dropout 0.3               | 25.2M      | 1.601 (2000)     | 1.965               |
| `bpe`         | BPE tokens instead of characters, dropout 0.3 | 11.0M     | 1.683 (1750)     | 1.852               |

![Loss curves](tiny-gpt/runs/loss.png)

- **Overfitting is the whole story.** The baseline's training loss ends at 0.79 while its val loss climbs back to 1.75 (right plot): it memorizes Mickiewicz instead of learning from him. The bigger the model, the faster: `big` (25M) reaches the lowest training loss of all (0.54) and the worst val loss at the end (1.97)
- **Fighting it helps, a little.** More dropout and a smaller model don't overfit within 5000 steps and give the best val losses, but all runs end up between 1.57 and 1.60: with 1 MB of text, the data is the limit, not the model
- **More context barely helps** (512 vs 256 characters: 1.588 vs 1.596) and overfits too
- **BPE is worse here**: with tokens of ~2.2 characters the corpus is only ~450k tokens, each token is seen less often, and the 1024-token vocabulary has to be learned from scratch. BPE pays off with more data

## Meter & rhyme evaluator

[`evaluator/evaluate.py`](evaluator/evaluate.py) scores any text, Mickiewicz's own or a model's, with numbers that say how much it looks like his verse:

| Score                | What it measures                                                                                                  |
| -------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `syllables`          | Syllables per line: in Polish one per vowel, except `i` before another vowel (*nie*, *się*, *zdrowie*)            |
| `same as previous %` | Lines with the same number of syllables as the line before: verse keeps one meter, whichever it is                |
| `13 syllables %`     | 13-syllable lines, the meter of Pan Tadeusz and the sonnets                                                       |
| `13 = 7+6 %`         | ...that also have a word break after the 7th syllable (the caesura)                                               |
| `rhyme AABB %`       | Lines that rhyme with the line before or after. A rhyme is everything from the next-to-last vowel on, since Polish stress falls there (*zdrowie / dowie* → *-owie*); sounds that are spelled differently count as the same (ó = u, rz = ż, y = i, ę = en before a consonant); a 1-syllable last word joins the word before (*złotym / po tym*) |
| `rhyme ±3 lines %`   | Lines that rhyme with any of the 3 lines around them (ABAB, ABBA)                                                 |
| `real words %`       | Words that exist in the training text (with `--train`)                                                            |
| `copied lines %`     | Lines that appear word for word in the training text: memorized rather than written (with `--train`)             |

```sh
python evaluator/evaluate.py some.txt other.txt --train tiny-gpt/data/mymickiewicz_char/train.txt
python evaluator/evaluate.py --works evaluator/data/val.jsonl   # one row per work
```

`--works` needs the `.jsonl` files from the [data-preprocessor release](https://github.com/mymickiewicz/data-preprocessor/releases/tag/v1.0.0) in `evaluator/data/`.

**Does it work?** On the validation works it finds what a reader would:

| Work                       | Syllables         | Same as previous | 13 = 7+6 | Rhyme AABB | Rhyme ±3 |
| -------------------------- | ----------------- | ---------------- | -------- | ---------- | -------- |
| Pan Tadeusz, book 12       | 13: 97%           | 95%              | 97%      | 91%        | 91%      |
| Grażyna                    | 11: 91%, 13: 8%   | 99%              | 8%       | 33%        | 93%      |
| Dziady III, Petersburg     | 11: 100%          | 100%             | 0%       | 49%        | 91%      |
| Rybka (ballad, ABAB)       | 8: 99%            | 99%              | 0%       | 0%         | 94%      |
| Świteź (alternating 8/11)  | 8: 50%, 11: 50%   | 0%               | 0%       | 0%         | 94%      |
| Sonnets (3)                | 13: 93–100%       | 85–100%          | 93–100%  | 29–43%     | 100%     |

And on Pan Tadeusz book 12 with its **lines shuffled**, the AABB rhyme score drops from 91% to **0.7%**; with the **words in every line shuffled**, the 7+6 caesura drops from 97% to **47%**. So the scores measure real structure, not chance. They're not perfect (Latin quotes, *Maryja* read as 3 syllables, a few typos), but the errors are the same for every text, so comparisons hold.

### Scoring the models

`compare.py`: 20 samples of 2000 characters from every model's best checkpoint (temperature 0.8), next to Mickiewicz's own text ([full table](tiny-gpt/runs/results.md)):

| Text                     | Syllables (mean) | Same as previous | 13 = 7+6 | Rhyme AABB | Rhyme ±3 | Real words | Copied lines |
| ------------------------ | ---------------- | ---------------- | -------- | ---------- | -------- | ---------- | ------------ |
| Mickiewicz: train        | 10.9             | 74%              | 53%      | 55%        | 79%      | 100%       | (it's the train text) |
| Mickiewicz: val (unseen) | 11.4             | 90%              | 37%      | 49%        | 93%      | 86%        | 0%           |
| `dropout-0.3`            | 11.9             | 12%              | 7%       | 2.9%       | 5.7%     | **92%**    | 5.2%         |
| `small`                  | 9.5              | 10%              | 6%       | 0.6%       | 2.0%     | 91%        | 3.4%         |
| `short`                  | 10.7             | 15%              | 6%       | 2.0%       | 3.2%     | 89%        | 0.6%         |
| `big`                    | 10.7             | 13%              | 7%       | 2.6%       | 4.9%     | 90%        | 0.8%         |
| `baseline`               | 11.5             | 9%               | 8%       | 1.5%       | 3.7%     | 88%        | 1.5%         |
| `context-512`            | 11.8             | 10%              | 8%       | 2.8%       | 5.4%     | 87%        | 2.6%         |
| `bpe`                    | 9.9              | 10%              | 6%       | 0.8%       | 1.9%     | 83%        | 2.2%         |

(Even Mickiewicz scores only 86% real words on the unseen val works: 14% of their words appear nowhere in the training text.)

Temperature, on the `baseline` model ([table](tiny-gpt/runs/temperature.md)): lower is safer, higher is wilder.

| Temperature | Real words | Copied lines |
| ----------- | ---------- | ------------ |
| 0.6         | 93%        | 6.1%         |
| 0.8         | 88%        | 1.5%         |
| 1.0         | 83%        | 0.8%         |
| 1.2         | 74%        | 0.5%         |

### What the tiny GPT learned

- **It learned:** how long a line is (~11 syllables on average, like the original), stanzas, capitals and punctuation, `«»` dialogue, Dziady's stage directions and character names, and words: ~90% of what it writes are real words from the corpus, with correct diacritics
- **It didn't learn meter or rhyme.** Only 10–15% of its lines keep the meter of the line before (Mickiewicz: 74–90%), and its rhyme scores (1–3%) are what shuffled lines get by chance. To rhyme, a model has to remember how the line before ended, ~40 characters back, and pick a word that ends the same *and* fits the meter: that needs far more text than 1 MB. No setting changed this: the lowest val loss didn't give more rhyme
- **Lower val loss ≠ better poetry.** The val loss measures predicting the next character, the evaluator measures verse; they only loosely agree. That's why the evaluator is needed for step 2
- **Lower temperature means more copying.** At 0.6, 6% of the lines are copied whole from the training text

The best model is `dropout-0.3`: the lowest val loss and the most real words. Step 1 did what it was for: it showed how training works and where the limit of 1 MB of text from scratch is.

## Step 2: chat with Mickiewicz (`fine-tune/`)

[Bielik-11B-v3.2-Instruct](https://huggingface.co/speakleash/Bielik-11B-v3.2-Instruct) (SpeakLeash, Polish, Apache 2.0) fine-tuned with QLoRA into a model that talks as Mickiewicz in the first person and writes verse in his style when asked. Everything runs locally: the training data is generated by Bielik itself in LM Studio, and the result is a GGUF file for LM Studio.

It has its own environment (Unsloth would change step 1's PyTorch):

```sh
python -m venv .venv-ft
.venv-ft\Scripts\activate
pip install -r fine-tune/requirements.txt
hf auth login        # Bielik is gated: accept its terms on Hugging Face first
```

| File                | What it does                                                                                                                                       |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data.py`           | The works and their titles, cut into passages of 8–24 lines along stanzas; the persona's system prompt                                              |
| `facts.md`          | 36 facts of his life, which the generated answers about it are grounded in                                                                          |
| `generate_data.py`  | Generates through LM Studio's local server: requests for real passages ("Napisz balladę o..."), questions about passages and about his life, answered as him |
| `build_dataset.py`  | Builds the chat dataset: those, plus "continue these lines" from the corpus and hand-written answers to "are you an AI?"; drops requests that quote or name their source |
| `train.py`          | QLoRA with Unsloth, loss on the answers only; evaluates and saves a checkpoint 8 times per epoch, ends with the best one, resumes after a crash      |
| `watch.py`          | Live progress of a training run in the terminal                                                                                                     |
| `export.py`         | Merges the adapter, converts to GGUF (llama.cpp) into LM Studio's models folder; makes the persona the default system prompt                       |
| `evaluate_chat.py`  | The same poem requests, continuations and persona questions for any model in LM Studio, scored with the evaluator                                  |

```sh
cd fine-tune
python generate_data.py --model bielik   # Bielik loaded in LM Studio as "bielik"; a few hours, continues where it stopped
python build_dataset.py
python train.py                          # ~50 min on an RTX 3090
python export.py
python evaluate_chat.py --model bielik-mickiewicz --name fine-tuned
```

### Chatting in LM Studio

Load **bielik-mickiewicz** and chat: leave the system prompt empty, the persona is built in (a system prompt of your own replaces it). **Turn the repeat penalty off** (model settings → Sampling → Repeat Penalty: unchecked or 1.0): LM Studio's default 1.1 penalizes tokens used recently, and the most frequent token in verse is the line break, so with it the model writes its poems as prose paragraphs.

### Step 2 results

**Data:** 4,441 training conversations (2.1M tokens): 1,448 "continue these lines", 1,397 poem requests, 1,448 questions about passages, 144 conversations about his life, 4 about being an AI. Val: 458 conversations about the 8 held-out works. Generated with Bielik in ~4 hours of GPU time.

**Training** (LoRA rank 32 on all linear layers, lr 1e-4, batch 16): the val loss fell from **1.587** (plain Bielik) to **1.217** after 1 epoch. A first run with 2 epochs did best at half an epoch (1.223) and then overfit (1.321 at the end), like the tiny GPT: hence 1 epoch, keeping the best checkpoint.

**Poems**, scored with the evaluator: 25 requests for poems written for the held-out works and 25 first lines of them to continue, temperature 0.8, repeat penalty off ([fine-tuned answers](fine-tune/runs/chat-fine-tuned.md), [plain Bielik's](fine-tune/runs/chat-base.md)):

| Model                          | Verse % | Same meter as previous | 13 = 7+6 | Rhyme AABB | Rhyme ±3 | Real words |
| ------------------------------ | ------- | ---------------------- | -------- | ---------- | -------- | ---------- |
| tiny GPT (`dropout-0.3`)       | 99%     | 12%                    | 7%       | 2.9%       | 5.7%     | 92%        |
| plain Bielik, requests         | 91%     | 22%                    | 9%       | 1.8%       | 2.4%     | 88%        |
| **fine-tuned, requests**       | 98%     | **29%**                | 12%      | 3.2%       | 4.8%     | 90%        |
| plain Bielik, continuations    | 100%    | 30%                    | 8%       | 3.6%       | 5.8%     | 91%        |
| **fine-tuned, continuations**  | 100%    | **32%**                | 9%       | **5.5%**   | **9.7%** | 88%        |
| *Mickiewicz, held-out works*   | *100%*  | *90%*                  | *37%*    | *49%*      | *93%*      | *86%*      |

**What fine-tuning changed:**

- **The voice.** Plain Bielik writes competent, modern-sounding verse ("Widziałem, jak wódz nasz, rycerz nieugięty"); the fine-tuned model writes like his early works and Dziady: archaic forms, «» dialogue, stage directions and characters (GUŚLARZ, CHÓR, DUCH), Pan Tadeusz's Lithuanian forests. A request for a ballad about a ghost in a mill came back as a scene from Dziady
- **Somewhat steadier meter** and a little more rhyme, but **rhyme is still far from his** (3–6% vs 49%): neither model really rhymes. Rhyme needs the end of the line planned from its start, which 1 epoch of LoRA on ~1,400 poems didn't teach
- **Persona answers:** shorter, warmer, in period language, and they handle anachronisms in character (mobile phones as «pudełeczko mieszczące się w kieszeni»). But they **make up facts about his life with confidence** (a Piarist college, arrest in 1820, Konrad Wallenrod written in Rome), as plain Bielik does
- **"Are you an AI?":** both models say no. The 4 hand-written answers were too few among 4,441 conversations

## Ideas for later

- [x] **Grounding:** [`chat`](https://github.com/mymickiewicz/chat) puts `facts.md` into the system prompt, so the persona sticks to its biography (in LM Studio's own chat, attach the file). Retrieving passages from his works is still open
- [ ] **Honesty about being a model:** ~100 varied "are you an AI / is this really him?" examples instead of 4
- [ ] **Rhyme:** generate several poems and keep the one the evaluator scores best (rerank); or more epochs on the poem tasks only, judged by the evaluator rather than the val loss
- [ ] Tag verse vs prose / drama in the data, so a model can be asked for one of them

## Data

The texts come from [Wolne Lektury](https://wolnelektury.pl) and are in the public domain. **Książka pochodzi z serwisu [Wolne Lektury](https://wolnelektury.pl).** Credits for every work are in `ATTRIBUTION.md`, attached to the [data-preprocessor releases](https://github.com/mymickiewicz/data-preprocessor/releases/latest). The data isn't stored in this repo.

## License

[GPL-3.0](LICENSE). The nanoGPT files in `tiny-gpt/` are © Andrej Karpathy, under the [MIT license](tiny-gpt/LICENSE).
