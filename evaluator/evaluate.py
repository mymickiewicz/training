"""
Meter & rhyme evaluator for Polish verse.

Scores a text (Mickiewicz's own, or a model's output) with numbers that say how
much it looks like his verse, so models can be compared with each other and
with the original:

- syllables per line, and how many lines are 13-syllable lines (Pan Tadeusz's
  meter) with a caesura (a word break) after the 7th syllable
- regularity: how many lines have the same number of syllables as the line
  before (verse keeps one meter, whichever it is)
- rhymes: how many lines rhyme with a neighbouring line (AABB), or with any of
  the 3 lines around them (ABAB, ABBA)
- real words: how many words exist in the training corpus (with --train)
- copied lines: how many lines appear word for word in the training corpus,
  i.e. were memorized rather than written (with --train)

Polish makes this fairly simple: every vowel is one syllable, except `i`
before another vowel, which only softens the consonant (nie, się, zdrowie), and
the stress is almost always on the next-to-last syllable, so a rhyme is
everything from the next-to-last vowel on (zdrowie / dowie → -owie).

$ python evaluator/evaluate.py samples.txt other.txt --train tiny-gpt/data/mymickiewicz_char/train.txt
$ python evaluator/evaluate.py --works evaluator/data/val.jsonl   # one row per work
"""
import argparse
import json
import re
import statistics
import sys
from collections import Counter

VOWELS = set('aąeęioóuy')
EOT = '<|endoftext|>'
WORD = re.compile(r"[a-ząćęłńóśźż]+", re.IGNORECASE)
MAX_VERSE_SYLLABLES = 20  # longer lines are prose (Księgi narodu, prefaces, Pan Tadeusz's book summaries)
RHYME_WINDOW = 3


def syllabic_vowels(word):
    """Positions of the vowels that make a syllable (i before another vowel doesn't, except in ii: pleba-ni-i)."""
    word = word.lower()
    return [
        i for i, ch in enumerate(word)
        if ch in VOWELS and not (ch == 'i' and i + 1 < len(word) and word[i + 1] in VOWELS - {'i'})
    ]


def syllables(word):
    return len(syllabic_vowels(word))


def words(line):
    return WORD.findall(line)


def line_syllables(line):
    return sum(syllables(w) for w in words(line))


def has_caesura(line, after=7):
    """A word ends exactly after the given syllable (words without vowels, like w / z, lean on the next one)."""
    count = 0
    for w in words(line):
        count += syllables(w)
        if count == after:
            return True
        if count > after:
            return False
    return False


def normalize_sound(word):
    """Spell alike what sounds alike: ó = u, rz = ż, ch = h, y = i (widzi / żydzi), ę ą before a consonant = en on (ręce / sukience)."""
    word = word.lower().replace('ó', 'u').replace('rz', 'ż').replace('ch', 'h').replace('y', 'i')
    return re.sub(r'([ęą])(?=[^aąeęioóuy])', lambda m: 'en' if m[1] == 'ę' else 'on', word)


def rhyme_key(line):
    """
    The rhyming part of a line's end: from the next-to-last vowel on.

    A 1-syllable last word has no stress of its own and is said together with
    the word before it (złotym / po tym), so it is joined to it.
    """
    ws = [w for w in words(line) if syllables(w) > 0]
    if not ws:
        return None, None
    word = ws[-1]
    if syllables(word) == 1 and len(ws) >= 2:
        word = ws[-2] + word
    word = normalize_sound(word)
    vowels = syllabic_vowels(word)
    return word[vowels[-2] if len(vowels) >= 2 else vowels[-1]:], word


def verse_lines(text):
    """Lines of verse: non-empty, not a work separator, not prose."""
    lines = []
    for line in text.split('\n'):
        line = line.strip()
        if not line or line == EOT or line.startswith('---'):
            continue
        lines.append(line)
    verse = [l for l in lines if 0 < line_syllables(l) <= MAX_VERSE_SYLLABLES]
    return lines, verse


def rhymes(a, b):
    (ka, wa), (kb, wb) = a, b
    return ka is not None and ka == kb and wa != wb  # the same word twice isn't a rhyme


def evaluate(text, train_words=None, train_lines=None):
    lines, verse = verse_lines(text)
    if not verse:
        return None
    counts = [line_syllables(l) for l in verse]
    keys = [rhyme_key(l) for l in verse]
    n = len(verse)

    adjacent = sum(
        (i > 0 and rhymes(keys[i], keys[i - 1])) or (i + 1 < n and rhymes(keys[i], keys[i + 1]))
        for i in range(n)
    )
    nearby = sum(
        any(rhymes(keys[i], keys[j]) for j in range(max(0, i - RHYME_WINDOW), min(n, i + RHYME_WINDOW + 1)) if j != i)
        for i in range(n)
    )
    thirteen = [l for l, c in zip(verse, counts) if c == 13]

    result = {
        'lines': len(lines),
        'verse %': 100 * n / len(lines),
        'syllables (mean)': statistics.mean(counts),
        'syllables (most common)': ', '.join(f'{c}: {100 * k / n:.0f}%' for c, k in Counter(counts).most_common(3)),
        'same as previous %': 100 * sum(a == b for a, b in zip(counts, counts[1:])) / max(1, n - 1),
        '13 syllables %': 100 * len(thirteen) / n,
        '13 = 7+6 %': 100 * sum(has_caesura(l) for l in thirteen) / n,
        'rhyme AABB %': 100 * adjacent / n,
        'rhyme ±3 lines %': 100 * nearby / n,
    }
    if train_words is not None:
        ws = [w.lower() for l in lines for w in words(l)]
        result['real words %'] = 100 * sum(w in train_words for w in ws) / max(1, len(ws))
    if train_lines is not None:
        result['copied lines %'] = 100 * sum(l in train_lines for l in verse) / n
    return result


def load_train(path):
    with open(path, encoding='utf-8') as f:
        text = f.read()
    train_words = {w.lower() for w in words(text)}
    train_lines = {l.strip() for l in text.split('\n') if len(l.strip()) > 10}
    return train_words, train_lines


def print_table(rows):
    """rows: list of (name, result dict)."""
    rows = [(name, r) for name, r in rows if r]
    if not rows:
        return
    keys = list(rows[0][1])
    width = max(len(name) for name, _ in rows)
    cols = [max(len(k), 10) for k in keys]
    fmt = lambda v: f'{v:.1f}' if isinstance(v, float) else str(v)
    cols = [max(c, *(len(fmt(r[k])) for _, r in rows)) for c, k in zip(cols, keys)]
    print(' | '.join([''.ljust(width)] + [k.ljust(c) for k, c in zip(keys, cols)]))
    print('-|-'.join(['-' * width] + ['-' * c for c in cols]))
    for name, r in rows:
        print(' | '.join([name.ljust(width)] + [fmt(r[k]).ljust(c) for k, c in zip(keys, cols)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('files', nargs='*', help='text files to score')
    parser.add_argument('--works', help='a {"work", "text"} .jsonl file: score every work on its own')
    parser.add_argument('--train', help='train.txt, for the real words and copied lines scores')
    parser.add_argument('--json', action='store_true', help='print JSON instead of a table')
    args = parser.parse_args()

    train_words, train_lines = load_train(args.train) if args.train else (None, None)
    rows = []
    for path in args.files:
        with open(path, encoding='utf-8') as f:
            rows.append((path, evaluate(f.read(), train_words, train_lines)))
    if args.works:
        with open(args.works, encoding='utf-8') as f:
            for line in f:
                work = json.loads(line)
                rows.append((work['work'], evaluate(work['text'], train_words, train_lines)))
    if not rows:
        parser.error('give some files or --works')

    if args.json:
        json.dump(dict(rows), sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        print_table(rows)


if __name__ == '__main__':
    main()
