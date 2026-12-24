import argparse
import os
import shutil
import yaml
import sentencepiece as spm
from transformers import LlamaTokenizer
from common import load, path, pick_langs


def train(vocab_size, inputs, spec, threads, out):
    os.makedirs(os.path.join(out, "hf"), exist_ok=True)
    spm.SentencePieceTrainer.train(input=",".join(inputs), model_prefix=os.path.join(out, "spm"),
                                   vocab_size=vocab_size, num_threads=threads, **spec)
    with open(os.path.join(out, "train_config.yaml"), "w") as f:
        yaml.safe_dump({"vocab_size": vocab_size, "inputs": inputs, "trainer_spec": spec}, f)
    shutil.copy(os.path.join(out, "spm.model"), os.path.join(out, "hf", "tokenizer.model"))
    LlamaTokenizer.from_pretrained(os.path.join(out, "hf"), legacy=False, add_bos_token=True,
                                   add_eos_token=False).save_pretrained(os.path.join(out, "hf"))
    print("saved", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="nb")
    ap.add_argument("--corpus_dir", default=path("data/tokenizer_corpus/small"))
    ap.add_argument("--vocab_sizes", default="16000,32000,64000")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--langs", default=None)
    a = ap.parse_args()
    spec = load("tokenizer.yaml")["trainer_spec"]
    inputs = [os.path.join(a.corpus_dir, f"{l}.txt") for l in pick_langs(a.langs)]
    for v in map(int, a.vocab_sizes.split(",")):
        train(v, inputs, spec, a.threads, path("tokenizers", f"{a.run}_{v // 1000}k"))


if __name__ == "__main__":
    main()
