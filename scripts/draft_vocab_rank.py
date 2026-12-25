#!/usr/bin/env python3
"""draft_vocab_rank.py -- a draft vocabulary: token ids by frequency over a text corpus.

    draft_vocab_rank.py TOKENIZER OUT [--corpus DIR] [--chars N] [--top N]

Writes OUT, one token id a line, most frequent first: the file the mistrallarge5 plugin's
`draft-vocab` option reads (its MTP head then drafts over the first draft-vocab-rows ids). The
verify is unchanged, so a better list only raises how often a draft is right; it cannot change
the output.

TOKENIZER is a Mistral tekken.json (read with mistral_common). The corpus is every parquet,
json or jsonl file under DIR's subdirectories, each subdirectory one source capped at N
characters (a third of that for a directory named *wikipedia*, its first eight language files),
so no one source dominates. Every string field of a row longer than 20 characters is counted.
Needs pyarrow (for parquet) and mistral_common.

NemoChonk-Nano's list (2026-12-18): 11.4M tokens over eleven sources (chat, code, math,
reasoning, tool calls, multilingual, a little Wikipedia); its top 32768 ids cover 96% of the
model's own greedy output on the e2e prompts, an id prefix of the same size 88%.
"""
import argparse
import glob
import json
import os

import numpy as np


def strings(x, out):
    if isinstance(x, str):
        out.append(x)
    elif isinstance(x, dict):
        for v in x.values():
            strings(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            strings(v, out)


def rows_of(path):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for g in range(pf.num_row_groups):
            yield from pf.read_row_group(g).to_pylist()
    elif path.endswith(".jsonl"):
        with open(path) as f:
            for line in f:
                yield json.loads(line)
    else:
        with open(path) as f:
            data = json.load(f)
        yield from (data if isinstance(data, list) else [data])


def texts_of(files, cap):
    got = 0
    for path in files:
        for row in rows_of(path):
            found = []
            strings(row, found)
            for s in found:
                if len(s) > 20:
                    yield s
                    got += len(s)
            if got >= cap:
                return


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tokenizer")
    ap.add_argument("out")
    ap.add_argument("--corpus", default="/mnt/gostar_data/datasets/qwen4q")
    ap.add_argument("--chars", type=int, default=4_000_000)
    ap.add_argument("--top", type=int, default=131072)
    a = ap.parse_args()

    from mistral_common.tokens.tokenizers.tekken import Tekkenizer
    tok = Tekkenizer.from_file(a.tokenizer)
    counts = np.zeros(tok.n_words, np.int64)
    for d in sorted(glob.glob(os.path.join(a.corpus, "*"))):
        files = sorted(glob.glob(os.path.join(d, "*.parquet")))
        files = files or sorted(glob.glob(os.path.join(d, "*.json*")))
        cap = a.chars
        if "wikipedia" in os.path.basename(d):
            files = [f for f in files if any(f".{l}__" in f for l in
                                             ("en", "zh", "de", "fr", "es", "ja", "ru", "pt"))][:8]
            cap //= 3
        n = 0
        for s in texts_of(files, cap):
            ids = tok.encode(s, bos=False, eos=False)
            np.add.at(counts, ids, 1)
            n += len(ids)
        print(f"{os.path.basename(d):45s} {n / 1e6:6.2f} Mtok", flush=True)
    order = np.argsort(-counts, kind="stable")
    order = order[counts[order] > 0][: a.top]
    with open(a.out, "w") as f:
        f.write("\n".join(map(str, order.tolist())) + "\n")
    print(f"{len(order)} ids over {counts.sum()} tokens -> {a.out}")


if __name__ == "__main__":
    main()
