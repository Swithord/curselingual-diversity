import os
import csv
from glob import glob

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM

from train_model import pack, collate

models_dir = os.path.expanduser('~/scratch/curselingual/models')
corpus_dir = os.path.expanduser('~/scratch/curselingual/corpus')
batch_size = 16


@torch.no_grad()
def test_loss(model, lang):
    test = load_from_disk(f'{corpus_dir}/{lang}/test')
    test = test.map(pack, batched=True, remove_columns=test.column_names)
    losses = []
    for i in range(0, len(test), batch_size):
        batch = collate(test.select(range(i, min(i + batch_size, len(test)))))
        ids = batch['input_ids'].cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            losses.append(model(input_ids=ids, labels=ids).loss.item() * len(ids))
    return sum(losses) / len(test)


if __name__ == '__main__':
    groups = {}
    for g in csv.DictReader(open('../../languages/groups.csv')):
        groups['-'.join(sorted(g['languages'].split(',')))] = g

    rows = []
    for path in sorted(glob(f'{models_dir}/*/model.safetensors')):
        model_id = os.path.basename(os.path.dirname(path))
        g = groups[model_id]
        model = AutoModelForCausalLM.from_pretrained(os.path.dirname(path)).cuda().eval()
        for lang in model_id.split('-'):
            loss = test_loss(model, lang)
            print(model_id, lang, round(loss, 4), flush=True)
            rows.append({'language': lang, 'model_id': model_id, 'k': g['k'], 'level': g['level'],
                         'rep': g['rep'], 'mpd': g['mpd'], 'test_loss': round(loss, 4)})

    # os.makedirs('../../results/pretrain', exist_ok=True)
    # with open('../../results/pretrain/test_loss.csv', 'w') as f:
    #     w = csv.DictWriter(f, fieldnames=rows[0].keys())
    #     w.writeheader()
    #     w.writerows(rows)
