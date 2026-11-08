import argparse
import multiprocessing as mp
import os
import random
import time
from common import tokenizer_cfg, select_languages, add_selection_args, path


def write_doc(f, text):
    n = 0
    for para in text.split("\n"):  # one paragraph per line: SentencePiece treats each line as a sentence
        para = para.strip()
        if para:
            line = para + "\n"
            f.write(line)
            n += len(line.encode("utf-8"))
    return n


def read_piece(repo_path, quota, min_chars, seed, dst):
    """Child process: read shuffled row groups of one part file until `quota` bytes."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    rng = random.Random(seed)
    pf = pq.ParquetFile(HfFileSystem().open(repo_path, block_size=8 << 20))
    groups = list(range(pf.num_row_groups))
    rng.shuffle(groups)
    n = 0
    with open(dst + ".part", "w", encoding="utf-8") as f:
        for g in groups:
            texts = pf.read_row_group(g, columns=["text"]).column("text").to_pylist()
            rng.shuffle(texts)
            for t in texts:
                if len(t) >= min_chars:
                    n += write_doc(f, t)
                    if n >= quota:
                        break
            if n >= quota:
                break
    os.replace(dst + ".part", dst)


def plan(lang, parts, budget, c, out_dir):
    rng = random.Random(f"{c['seed']}-{lang}")
    chosen = rng.sample(parts, min(c["parts_per_language"], len(parts)))
    pdir = os.path.join(out_dir, ".pieces")
    return [dict(lang=lang, args=(f"datasets/{c['dataset']}/{p}", budget / len(chosen), c["min_doc_chars"],
                                  f"{c['seed']}-{lang}-{i}", os.path.join(pdir, f"{lang}.{i}.txt")))
            for i, p in enumerate(chosen)]


def run_tasks(tasks, workers, timeout, retries):
    ctx = mp.get_context("spawn")
    pending = [t for t in tasks if not os.path.exists(t["args"][-1])]
    for t in pending:
        t["tries"] = 0
    running = []
    while pending or running:
        while pending and len(running) < workers:
            t = pending.pop(0)
            t["tries"] += 1
            t["proc"] = ctx.Process(target=read_piece, args=t["args"], daemon=True)
            t["start"] = time.time()
            t["proc"].start()
            running.append(t)
        time.sleep(1)
        for t in list(running):
            p, name = t["proc"], os.path.basename(t["args"][-1])
            hung = p.is_alive() and time.time() - t["start"] > timeout
            if p.is_alive() and not hung:
                continue
            if hung:
                p.terminate()
                p.join(5)
                if p.is_alive():
                    p.kill()
            p.join()
            running.remove(t)
            if not hung and p.exitcode == 0 and os.path.exists(t["args"][-1]):
                continue
            why = f"timeout {timeout}s" if hung else f"exit {p.exitcode}"
            if t["tries"] >= retries:
                raise SystemExit(f"{name}: gave up after {t['tries']} tries ({why})")
            print(f"  [retry] {name}: {why}, try {t['tries'] + 1}/{retries}", flush=True)
            pending.append(t)


def main():
    cfg = tokenizer_cfg()
    c = cfg["corpus"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="small", choices=list(cfg["presets"]))
    ap.add_argument("--run", default=None, help="run name (default: preset name)")
    ap.add_argument("--bytes", type=int, default=None, help="override bytes per language")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=None, help="seconds per part read (default: scales with budget)")
    ap.add_argument("--retries", type=int, default=6)
    add_selection_args(ap)
    a = ap.parse_args()
    run = a.run or a.preset
    budget = a.bytes or cfg["presets"][a.preset]["bytes_per_language"]
    timeout = a.timeout or int(300 + budget / 1e6 * 10)  # small: ~400 s, full: ~2300 s
    langs = select_languages(a.groups, a.langs)
    out_dir = path(c["out_dir"], run)
    os.makedirs(os.path.join(out_dir, ".pieces"), exist_ok=True)
    todo = [l for l in langs if not os.path.exists(os.path.join(out_dir, f"{l}.txt"))]
    print(f"run={run} langs={len(langs)} todo={len(todo)} budget={budget / 1e6:.0f} MB/lang -> {out_dir}", flush=True)

    if todo:
        from huggingface_hub import HfApi
        files = HfApi().list_repo_files(c["dataset"], repo_type="dataset")
        tasks = []
        for l in todo:
            parts = sorted(f for f in files if f.startswith(f"{l}/") and f.endswith(".parquet"))
            if not parts:
                raise SystemExit(f"no CulturaX parquet files for {l}")
            tasks += plan(l, parts, budget, c, out_dir)
        # interleave languages so each finishes early instead of all at the end
        tasks.sort(key=lambda t: t["args"][-1].rsplit(".", 2)[-2])
        run_tasks(tasks, a.workers, timeout, a.retries)
        for l in todo:
            pieces = sorted(t["args"][-1] for t in tasks if t["lang"] == l)
            with open(os.path.join(out_dir, f"{l}.txt.part"), "w", encoding="utf-8") as out:
                for p in pieces:
                    out.write(open(p, encoding="utf-8").read())
            os.replace(os.path.join(out_dir, f"{l}.txt.part"), os.path.join(out_dir, f"{l}.txt"))
            for p in pieces:
                os.remove(p)
            print(f"  {l}: {os.path.getsize(os.path.join(out_dir, l + '.txt')) / 1e6:.1f} MB ({len(pieces)} parts)", flush=True)

    with open(os.path.join(out_dir, "stats.tsv"), "w") as f:
        for l in langs:
            f.write(f"{l}\t{os.path.getsize(os.path.join(out_dir, l + '.txt'))}\n")


if __name__ == "__main__":
    main()
