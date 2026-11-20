import argparse
import multiprocessing as mp
import os
import random
import time
from common import load, path, pick_langs


def read_part(repo_path, quota, min_chars, seed, dst):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    rng = random.Random(seed)
    pf = pq.ParquetFile(HfFileSystem().open(repo_path, block_size=8 << 20))
    groups = list(range(pf.num_row_groups))
    rng.shuffle(groups)
    n = 0
    with open(dst + ".tmp", "w", encoding="utf-8") as f:
        for g in groups:
            texts = pf.read_row_group(g, columns=["text"]).column("text").to_pylist()
            rng.shuffle(texts)
            for t in texts:
                if len(t) < min_chars:
                    continue
                for line in filter(None, (p.strip() for p in t.split("\n"))):
                    f.write(line + "\n")
                    n += len(line.encode()) + 1
                if n >= quota:
                    break
            if n >= quota:
                break
    os.replace(dst + ".tmp", dst)


def run_all(tasks, workers, timeout, retries):
    ctx = mp.get_context("spawn")
    pending = [dict(args=a, tries=0) for a in tasks if not os.path.exists(a[-1])]
    running = []
    while pending or running:
        while pending and len(running) < workers:
            t = pending.pop(0)
            t["tries"] += 1
            t["proc"] = ctx.Process(target=read_part, args=t["args"], daemon=True)
            t["start"] = time.time()
            t["proc"].start()
            running.append(t)
        time.sleep(1)
        for t in list(running):
            p = t["proc"]
            hung = p.is_alive() and time.time() - t["start"] > timeout
            if p.is_alive() and not hung:
                continue
            if hung:
                p.kill()
            p.join()
            running.remove(t)
            if os.path.exists(t["args"][-1]):
                continue
            if t["tries"] >= retries:
                raise SystemExit(f"gave up on {t['args'][-1]}")
            pending.append(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="small")
    ap.add_argument("--bytes", type=int, default=10_000_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--langs", default=None)
    a = ap.parse_args()
    c = load("tokenizer.yaml")["corpus"]
    out = path(c["out_dir"], a.run)
    os.makedirs(os.path.join(out, ".pieces"), exist_ok=True)
    todo = [l for l in pick_langs(a.langs) if not os.path.exists(os.path.join(out, f"{l}.txt"))]
    print(f"{len(todo)} languages to sample -> {out}", flush=True)
    if not todo:
        return
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(c["dataset"], repo_type="dataset")
    tasks, pieces = [], {}
    for l in todo:
        parts = sorted(f for f in files if f.startswith(f"{l}/") and f.endswith(".parquet"))
        chosen = random.Random(f"{c['seed']}-{l}").sample(parts, min(c["parts_per_language"], len(parts)))
        pieces[l] = [os.path.join(out, ".pieces", f"{l}.{i}.txt") for i in range(len(chosen))]
        tasks += [(f"datasets/{c['dataset']}/{p}", a.bytes / len(chosen), c["min_doc_chars"], f"{c['seed']}-{l}-{i}", pieces[l][i])
                  for i, p in enumerate(chosen)]
    run_all(tasks, a.workers, 300 + a.bytes / 1e5, a.retries)
    for l in todo:
        with open(os.path.join(out, f"{l}.txt"), "w", encoding="utf-8") as f:
            for p in pieces[l]:
                f.write(open(p, encoding="utf-8").read())
                os.remove(p)
        print(f"{l}: {os.path.getsize(os.path.join(out, l + '.txt')) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
