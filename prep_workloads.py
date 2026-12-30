#!/usr/bin/env python3
"""Build token-level workload pools for the reproduction.

  python prep_workloads.py --tokenizer facebook/opt-2.7b --download --out data/

Writes data/sharegpt.jsonl and data/alpaca.jsonl, one row per request:
  {"prompt_ids": [...], "prompt_len": P, "output_len": O}
output_len is the length of the dataset's reference reply (as in the paper, the
system is forced to generate that many tokens, see gpu/client_poisson.py).

Filters follow vLLM's benchmark_serving convention as I remember it (UNVERIFIED):
drop prompt<4 or output<4 tokens, prompt>1024, prompt+output>2048.
NOTE: dataset file names/URLs below are from memory; if a download fails, fetch
the files by hand and pass --sharegpt / --alpaca.
"""
import argparse
import json
import os
import urllib.request

SHAREGPT_REPO = ("anon8231489123/ShareGPT_Vicuna_unfiltered", "ShareGPT_V3_unfiltered_cleaned_split.json")
ALPACA_URL = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"


def sharegpt_pairs(rows):
    """first (human -> gpt) exchange of every conversation"""
    for d in rows:
        conv = d.get("conversations") or []
        for a, b in zip(conv, conv[1:]):
            if a.get("from") == "human" and b.get("from") == "gpt":
                yield a["value"], b["value"]
                break


def alpaca_pairs(rows):
    for d in rows:
        p = d["instruction"] + ("\n" + d["input"] if d.get("input") else "")
        yield p, d["output"]


def build_pool(pairs, tok_prompt, tok_out, max_prompt=1024, max_total=2048, min_len=4, limit=None):
    out = []
    for p, o in pairs:
        pi, oi = tok_prompt(p), tok_out(o)
        if len(pi) < min_len or len(oi) < min_len or len(pi) > max_prompt or len(pi) + len(oi) > max_total:
            continue
        out.append({"prompt_ids": pi, "prompt_len": len(pi), "output_len": len(oi)})
        if limit and len(out) >= limit:
            break
    return out


def summarize(name, pool):
    n = len(pool)
    mp = sum(r["prompt_len"] for r in pool) / n
    mo = sum(r["output_len"] for r in pool) / n
    print(f"{name}: n={n} mean_prompt={mp:.1f} mean_output={mo:.1f}")
    return mp, mo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="facebook/opt-2.7b")
    ap.add_argument("--sharegpt", default="data/ShareGPT_V3_unfiltered_cleaned_split.json")
    ap.add_argument("--alpaca", default="data/alpaca_data.json")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", default="data")
    ap.add_argument("--limit", type=int, default=20000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.download:
        try:
            if not os.path.exists(a.sharegpt):
                from huggingface_hub import hf_hub_download
                p = hf_hub_download(SHAREGPT_REPO[0], SHAREGPT_REPO[1], repo_type="dataset")
                os.makedirs(os.path.dirname(a.sharegpt) or ".", exist_ok=True)
                os.replace(p, a.sharegpt) if os.path.dirname(p) == os.path.dirname(a.sharegpt) else __import__("shutil").copy(p, a.sharegpt)
            if not os.path.exists(a.alpaca):
                urllib.request.urlretrieve(ALPACA_URL, a.alpaca)
        except Exception as e:  # noqa
            raise SystemExit(f"download failed ({e}); fetch the files manually and pass --sharegpt/--alpaca")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    tp = lambda s: tok(s).input_ids                          # includes BOS, as the server will see it
    to = lambda s: tok(s, add_special_tokens=False).input_ids
    stats = {}
    for name, path, gen in (("sharegpt", a.sharegpt, sharegpt_pairs), ("alpaca", a.alpaca, alpaca_pairs)):
        rows = json.load(open(path))
        pool = build_pool(gen(rows), tp, to, limit=a.limit)
        with open(f"{a.out}/{name}.jsonl", "w") as f:
            for r in pool:
                f.write(json.dumps(r) + "\n")
        stats[name] = summarize(name, pool)
    (sp, so), (ap_, ao) = stats["sharegpt"], stats["alpaca"]
    print(f"ShareGPT/Alpaca ratio: prompt {sp/ap_:.1f}x, output {so/ao:.1f}x   (paper states ~8.4x and ~5.8x)")
    print("Differences are expected (tokenizer, filters, which turns); report yours, do not tune to match.")


if __name__ == "__main__":
    main()
