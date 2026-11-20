import os
from glob import glob
from argparse import ArgumentParser
from itertools import chain

import torch
from datasets import concatenate_datasets, load_from_disk
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

lr = 5e-4
seq_len = 2048
global_batch = 128
per_device_batch = 16
world_size = int(os.environ.get('WORLD_SIZE', 1))
grad_steps = global_batch // (per_device_batch * world_size)


def init_model(tokenizer):
    config = AutoConfig.from_pretrained(
        'HuggingFaceTB/SmolLM-135M',
        vocab_size=len(tokenizer),
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = AutoModelForCausalLM.from_config(config)
    return model


def pack(batch):
    """given a batch of documents, pack them into lists of fixed length (seq_len)"""
    ids = list(chain(*batch['input_ids']))
    n = len(ids) // seq_len * seq_len
    return {'input_ids': [ids[i:i + seq_len] for i in range(0, n, seq_len)]}


def collate(examples):
    ids = torch.tensor([e['input_ids'] for e in examples])
    return {'input_ids': ids, 'labels': ids}


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--langs', nargs='+', required=True)
    args = parser.parse_args()
    out_dir = os.path.expanduser(f'~/scratch/curselingual/models/{"-".join(sorted(args.langs))}')

    tokenizer = AutoTokenizer.from_pretrained('../../tokenizers/nb_32k/hf')
    model = init_model(tokenizer)

    training_args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=per_device_batch,
        per_device_eval_batch_size=per_device_batch,
        gradient_accumulation_steps=grad_steps,
        num_train_epochs=1,
        learning_rate=lr,
        lr_scheduler_type='cosine',
        weight_decay=0.01,
        warmup_steps=100,
        bf16=True,
        logging_steps=10,
        eval_strategy='steps',
        eval_steps=100,
        save_total_limit=1
    )

    with training_args.main_process_first():
        train = concatenate_datasets([load_from_disk(f'~/scratch/curselingual/corpus/{l}/train') for l in args.langs])
        train = train.map(pack, batched=True, remove_columns=train.column_names, num_proc=len(os.sched_getaffinity(0)))
        # separate out each lang's val set, so we can verify convergence for each language
        val = {l: load_from_disk(f'~/scratch/curselingual/corpus/{l}/val') for l in args.langs}
        val = {l: v.map(pack, batched=True, remove_columns=v.column_names) for l, v in val.items()}

    trainer = Trainer(model=model, args=training_args, train_dataset=train, eval_dataset=val, data_collator=collate)
    # resume from the last checkpoint if the job hit the 3h limit and was requeued;
    # skip checkpoints without trainer_state.json, the job was killed while saving them
    done = [c for c in glob(f'{out_dir}/checkpoint-*') if os.path.exists(f'{c}/trainer_state.json')]
    last = max(done, key=lambda c: int(c.split('-')[-1]), default=None)
    trainer.train(resume_from_checkpoint=last)
    trainer.save_model(out_dir)
