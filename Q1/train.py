import sys, os, time, json, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore", message=".*resume_download.*")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torch")

import torch
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from utils import load_jsonl
from dataset import mark_entities

MODEL      = "Qwen/Qwen2.5-1.5B"
EPOCHS     = 2
BATCH_SIZE = 8
GRAD_ACCUM = 4     # effective batch = 32
MAX_LEN    = 256
LR         = 2e-4

E1_OPEN  = "[E1]";  E1_CLOSE = "[/E1]"
E2_OPEN  = "[E2]";  E2_CLOSE = "[/E2]"
SPECIAL_TOKENS = [E1_OPEN, E1_CLOSE, E2_OPEN, E2_CLOSE]


class REDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels    = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def collate_fn(batch):
    input_ids = torch.nn.utils.rnn.pad_sequence(
        [b["input_ids"] for b in batch], batch_first=True, padding_value=0)
    attn = torch.nn.utils.rnn.pad_sequence(
        [b["attention_mask"] for b in batch], batch_first=True, padding_value=0)
    labels = torch.stack([b["labels"] for b in batch])
    return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}


def get_entity_span_rep(hidden, input_ids, e1_o, e1_c, e2_o, e2_c):
    reps = []
    for i in range(input_ids.size(0)):
        tok = input_ids[i]

        def span_rep(open_id, close_id):
            op = (tok == open_id).nonzero(as_tuple=True)[0]
            cl = (tok == close_id).nonzero(as_tuple=True)[0]
            if len(op) > 0 and len(cl) > 0:
                s, e = op[0].item() + 1, cl[0].item()
                if s < e:
                    return hidden[i, s:e].mean(dim=0)
                return hidden[i, op[0]]
            return hidden[i, -1]

        reps.append(torch.cat([span_rep(e1_o, e1_c), span_rep(e2_o, e2_c)]))
    return torch.stack(reps)


def load_all_data(base_dir):
    """
    Load ALL available labelled data:
      - English NYT-10 (large corpus)
      - Hindi   (labels in Hindi script  -> normalise via hi_map)
      - Kannada (labels in Kannada script -> normalise via kn_map)
      - Oriya   (labels already English)
      - Tulu    (labels already English)
    All labels normalised to English for the classifier.
    """
    all_texts, all_labels = [], []
    label_set = set()

    # Build label vocab from English (source of truth)
    en_data = load_jsonl(os.path.join(base_dir, "en_sft_dataset", "train.jsonl"))
    for d in en_data:
        for r in d["relationMentions"]:
            label_set.add(r["label"])

    label_list = sorted(label_set)
    label2id   = {l: i for i, l in enumerate(label_list)}

    def add(data, inv_map=None):
        for d in data:
            for r in d["relationMentions"]:
                lbl = r["label"]
                if inv_map:
                    lbl = inv_map.get(lbl, lbl)
                if lbl in label2id:
                    all_texts.append(
                        mark_entities(d["sentText"], r["em1Text"], r["em2Text"]))
                    all_labels.append(label2id[lbl])

    # English
    add(en_data)

    # Hindi and Kannada — labels in Indic script, use inverse map
    for lang in ["hi", "kn"]:
        mp = json.load(open(os.path.join(base_dir, "sft_dataset",
                                         f"{lang}_map.json"), encoding="utf-8"))
        add(load_jsonl(os.path.join(base_dir, "sft_dataset",
                                    f"{lang}_train.jsonl")),
            {v: k for k, v in mp.items()})

    # Oriya — labels already in English
    or_path = os.path.join(base_dir, "sft_dataset", "or_train.jsonl")
    if os.path.exists(or_path):
        add(load_jsonl(or_path))

    # Tulu — labels already in English
    for fname in ["tcy_train.jsonl", "tcy_val.jsonl"]:
        p = os.path.join(base_dir, "sft_dataset", fname)
        if os.path.exists(p):
            add(load_jsonl(p))
            break

    return all_texts, all_labels, label_list


def train(output_dir):
    base   = os.path.dirname(os.path.dirname(__file__))
    cuda   = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    print(f"Device: {device}")

    print("Loading data...")
    t0 = time.time()
    texts, labels, label_list = load_all_data(base)
    print(f"  {len(texts)} examples | {len(label_list)} labels | "
          f"loaded in {time.time()-t0:.1f}s")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.add_tokens(SPECIAL_TOKENS)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.float16 if cuda else torch.float32,
        device_map="auto",
    )
    model.resize_token_embeddings(len(tokenizer))

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.1, bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    counts  = Counter(labels)
    total   = len(labels)
    weights = torch.tensor(
        [total / (len(label_list) * counts.get(i, 1)) for i in range(len(label_list))],
        dtype=torch.float,
    ).to(device)

    print("Tokenising dataset...")
    t0 = time.time()
    encodings = tokenizer(texts, truncation=True, max_length=MAX_LEN, padding=False)
    print(f"  Tokenised in {time.time()-t0:.1f}s")

    dataset = REDataset(encodings, labels)
    loader  = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=2, pin_memory=cuda)

    classifier = torch.nn.Linear(
        model.config.hidden_size * 2, len(label_list)).to(device)

    total_steps  = (len(loader) // GRAD_ACCUM) * EPOCHS
    warmup_steps = max(1, total_steps // 10)
    optimizer    = torch.optim.AdamW(
        list(filter(lambda p: p.requires_grad, model.parameters()))
        + list(classifier.parameters()),
        lr=LR, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps)

    e1_o = tokenizer.convert_tokens_to_ids(E1_OPEN)
    e1_c = tokenizer.convert_tokens_to_ids(E1_CLOSE)
    e2_o = tokenizer.convert_tokens_to_ids(E2_OPEN)
    e2_c = tokenizer.convert_tokens_to_ids(E2_CLOSE)

    model.train(); classifier.train()
    print(f"\nStarting training — {EPOCHS} epochs | "
          f"{len(loader)} steps/epoch | "
          f"effective batch {BATCH_SIZE * GRAD_ACCUM}")

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        total_loss  = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(loader, 1):
            ids  = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            lbls = batch["labels"].to(device)

            out    = model(input_ids=ids, attention_mask=attn,
                           output_hidden_states=True)
            hidden = get_entity_span_rep(
                out.hidden_states[-1].float(), ids,
                e1_o, e1_c, e2_o, e2_c)
            logits = classifier(hidden)
            loss   = torch.nn.functional.cross_entropy(
                logits, lbls, weight=weights)
            (loss / GRAD_ACCUM).backward()

            if step % GRAD_ACCUM == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(classifier.parameters()), 1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad()

            total_loss += loss.item()

            if step % 500 == 0:
                elapsed = time.time() - epoch_start
                eta     = elapsed / step * (len(loader) - step)
                print(f"  [{epoch}/{EPOCHS}] step {step}/{len(loader)} | "
                      f"loss {total_loss/step:.4f} | "
                      f"elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

        elapsed  = time.time() - epoch_start
        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch}/{EPOCHS} done — "
              f"avg loss: {avg_loss:.4f} | "
              f"time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
        torch.cuda.empty_cache()

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    torch.save(classifier.state_dict(),
               os.path.join(output_dir, "classifier.pt"))
    json.dump(label_list,
              open(os.path.join(output_dir, "labels.json"), "w"))
    print(f"\nModel saved to {output_dir}")


if __name__ == "__main__":
    train(sys.argv[1])
