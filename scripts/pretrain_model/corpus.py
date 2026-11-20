from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
import os
import sys

langs = {
    "en": "stan1293",
    "es": "stan1288",
    "de": "stan1295",
    "fr": "stan1290",
    "it": "ital1282",
    "pt": "port1283",
    "pl": "poli1260",
    "nl": "dutc1256",
    "tr": "nucl1301",
    "cs": "czec1258",
    "vi": "viet1252",
    "hu": "hung1274",
    "ro": "roma1327",
    "sv": "swed1254",
    "fi": "finn1318",
    "da": "dani1285",
    "no": "norw1258",
    "sk": "slov1269",
    "lt": "lith1251",
    "ca": "stan1289",
    "id": "indo1316",
    "et": "esto1258",
    "sl": "slov1268",
    "lv": "latv1249",
    "sq": "tosk1239",
    "az": "nort2697",
    "is": "icel1247",
    "gl": "gali1258",
    "eu": "basq1248",
    "af": "afri1274",
}


if __name__ == '__main__':
    tokenizer = AutoTokenizer.from_pretrained('../../tokenizers/nb_32k/hf')
    splits = {'train': 1e9, 'val': 1e6, 'test': 1e6}
 
    def tokenize(batch):
        ids = [x + [tokenizer.eos_token_id] for x in tokenizer(batch['text'], add_special_tokens=False)['input_ids']]
        return {'input_ids': ids, 'n': [len(x) for x in ids]}
 
    for lang in sys.argv[1:] or langs:
        print(f'creating splits for {lang}')
        ds = load_dataset('uonlp/CulturaX', data_files=f'{lang}/{lang}_part_0000*.parquet', split='train')
        ds = ds.shuffle(seed=0)
        ds = ds.map(tokenize, batched=True, num_proc=len(os.sched_getaffinity(0)), remove_columns=ds.column_names)
 
        lens = list(ds['n'])
        start = 0
        for split, n in splits.items():
            end, total = start, 0
            while total < n and end < len(ds):
                total += lens[end]
                end += 1
            ds.select(range(start, end)).save_to_disk(f'~/scratch/curselingual/corpus/{lang}/{split}')
            start = end
