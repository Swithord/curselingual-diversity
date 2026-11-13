from datasets import load_dataset, Dataset
from transformers import AutoTokenizer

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
    tokenizer = AutoTokenizer.from_pretrained('../tokenizers/nb_32k/hf')
    splits = {'train': 1e9, 'val': 1e6, 'test': 1e6}

    def get_split(docs, n_tokens):
        total = 0
        for doc in docs:
            ids = tokenizer(doc['text'], add_special_tokens=False)['input_ids'] + [tokenizer.eos_token_id]
            yield {'input_ids': ids}
            total += len(ids)
            if total >= n_tokens:
                return

    for lang in langs:
        ds = load_dataset('uonlp/CulturaX', lang, split='train').shuffle(seed=0)
        docs = iter(ds)
        consumed = 0
        for split, n_tokens in splits.items():
            print(f'creating {split} split for {lang}')
            out = Dataset.from_generator(get_split, gen_kwargs={'docs': ds.skip(consumed), 'n_tokens': n_tokens})
            out.save_to_disk(f'../corpus/{lang}/{split}')
            consumed += len(out)
