"""Train the shared SentencePiece BPE + byte-fallback tokenizer (EuroLLM / LLaMA-2 recipe).

Run:  python scripts/train_tokenizer.py --preset small --run small
      python scripts/train_tokenizer.py --preset full --run final --groups k4_low,k4_high
Output: tokenizers/<run>_<V>k/{spm.model,spm.vocab,train_config.yaml,hf/}
"""
import argparse
import glob
import os
import yaml
import sentencepiece as spm
from common import tokenizer_cfg, select_languages, add_selection_args, path


def export_hf(out):
    """Save a Hugging Face copy (LLaMA-2 convention: <s> prepended, no </s>) under out/hf.
    transformers>=5 ignores vocab_file in the constructor, so we load from a folder that
    holds tokenizer.model. Verified to match SentencePiece ids except for a single leading
    space at the very start of a string, which HF drops (same as the official LLaMA tokenizers).
    For exact parity in training code, use spm.model with sentencepiece directly."""
    import shutil
    import sentencepiece as spm_
    from transformers import LlamaTokenizer
    hf_dir = os.path.join(out, "hf")
    os.makedirs(hf_dir, exist_ok=True)
    shutil.copy(os.path.join(out, "spm.model"), os.path.join(hf_dir, "tokenizer.model"))
    tok = LlamaTokenizer.from_pretrained(hf_dir, legacy=False, add_bos_token=True, add_eos_token=False)
    tok.save_pretrained(hf_dir)
    sp = spm_.SentencePieceProcessor(model_file=os.path.join(out, "spm.model"))
    probe = ["Thứ Hai, ngày 1234 — Köln 🙂", "Größenordnung çağrı žluťoučký kůň", "a\nb\tc"]
    bad = [x for x in probe if tok.encode(x, add_special_tokens=False) != sp.encode(x)]
    if bad:
        raise RuntimeError(f"HF export does not match sentencepiece on: {bad}")


def train(vocab_size, cfg, inputs, threads, out_root, run, sentence_size=None):
    out = os.path.join(out_root, f"{run}_{vocab_size // 1000}k")
    os.makedirs(out, exist_ok=True)
    spec = dict(cfg["trainer_spec"])
    if sentence_size:
        spec["input_sentence_size"] = sentence_size
    spm.SentencePieceTrainer.train(
        input=",".join(inputs),
        model_prefix=os.path.join(out, "spm"),
        vocab_size=vocab_size,
        num_threads=threads,
        **spec,
    )
    with open(os.path.join(out, "train_config.yaml"), "w") as f:
        yaml.safe_dump({"run": run, "vocab_size": vocab_size, "inputs": inputs, "trainer_spec": spec}, f)
    export_hf(out)
    print(f"saved {out}")
    return out


def main():
    cfg = tokenizer_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="small", choices=list(cfg["presets"]))
    ap.add_argument("--run", default=None, help="run name (default: preset name); reads data/tokenizer_corpus/<run>")
    ap.add_argument("--vocab_sizes", default=None, help="comma list; overrides the preset")
    ap.add_argument("--corpus_dir", default=None)
    add_selection_args(ap)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--input_sentence_size", type=int, default=None)
    ap.add_argument("--out_root", default=path("tokenizers"))
    a = ap.parse_args()
    run = a.run or a.preset
    corpus_dir = a.corpus_dir or path(cfg["corpus"]["out_dir"], run)
    langs = select_languages(a.groups, a.langs)
    inputs = [os.path.join(corpus_dir, f"{lg}.txt") for lg in langs]
    missing = [p for p in inputs if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"missing corpus files: {missing}\nrun scripts/sample_tokenizer_corpus.py first")
    sizes = [int(v) for v in a.vocab_sizes.split(",")] if a.vocab_sizes else cfg["presets"][a.preset]["vocab_sizes"]
    print(f"run={run} langs={len(langs)} vocab_sizes={sizes}")
    for v in sizes:
        train(v, cfg, inputs, a.threads, a.out_root, run, a.input_sentence_size)


if __name__ == "__main__":
    main()
