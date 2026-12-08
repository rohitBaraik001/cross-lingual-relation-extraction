import sys, os, time, json, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torch")

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from utils import load_jsonl

MODEL      = "Qwen/Qwen2.5-1.5B"
EPOCHS     = 2
BATCH_SIZE = 4
GRAD_ACCUM = 4      # effective batch = 16
MAX_LEN    = 512
LR         = 3e-4

# Instruction prefix helps cross-lingual transfer by priming the model for RE
INSTRUCTION = (
    "You are a relation extraction system. "
    "Given a sentence and two entities, output the relation label from the ontology. "
    "Output only the label string, nothing else.\n\n"
)


def make_prompt(sent, e1, e2):
    """
    Instruction-style prompt. Same format used at inference.
    The instruction prefix helps the model generalise to unseen languages
    by framing the task clearly regardless of sentence language.
    """
    return (
        INSTRUCTION
        + f"Sentence: {sent}\n"
        + f"Entity1: {e1}\n"
        + f"Entity2: {e2}\n"
        + "Relation:"
    )


# ── Dataset ───────────────────────────────────────────────────────────────────

class SFTDataset(Dataset):
    """
    Each example = prompt_ids + [space + label_ids] + [EOS].
    Loss computed ONLY on label + EOS tokens (prompt masked to -100).
    """
    def __init__(self, examples, tokenizer, max_length=MAX_LEN):
        self.items = []
        eos_id     = tokenizer.eos_token_id
        bad        = 0

        for prompt, label in examples:
            prompt_ids = tokenizer(
                prompt, truncation=True, max_length=max_length,
                add_special_tokens=True,
            )["input_ids"]

            label_ids = tokenizer(
                " " + label, truncation=False,
                add_special_tokens=False,
            )["input_ids"] + [eos_id]

            full_ids = (prompt_ids + label_ids)[:max_length]
            attn     = [1] * len(full_ids)

            p_len = min(len(prompt_ids), len(full_ids))
            lbls  = [-100] * p_len + full_ids[p_len:]
            lbls  = lbls[:len(full_ids)]

            if all(l == -100 for l in lbls):
                bad += 1
                continue

            self.items.append({
                "input_ids":      torch.tensor(full_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn,     dtype=torch.long),
                "labels":         torch.tensor(lbls,     dtype=torch.long),
            })

        if bad > 0:
            print(f"  Skipped {bad} degenerate examples (label fully truncated)")

    def __len__(self):          return len(self.items)
    def __getitem__(self, idx): return self.items[idx]


def collate_fn(batch, pad_id):
    max_len = max(b["input_ids"].size(0) for b in batch)
    ids_l, attn_l, lbl_l = [], [], []
    for b in batch:
        pad = max_len - b["input_ids"].size(0)
        ids_l.append( torch.cat([b["input_ids"],
                                  torch.full((pad,), pad_id, dtype=torch.long)]))
        attn_l.append(torch.cat([b["attention_mask"],
                                  torch.zeros(pad,          dtype=torch.long)]))
        lbl_l.append( torch.cat([b["labels"],
                                  torch.full((pad,), -100,  dtype=torch.long)]))
    return {
        "input_ids":      torch.stack(ids_l),
        "attention_mask": torch.stack(attn_l),
        "labels":         torch.stack(lbl_l),
    }


# ── Data loading ──────────────────────────────────────────────────────────────

def build_examples(base_dir):
    """
    Collect (prompt, english_label) pairs from all languages.
    Normalise Indic labels back to English for all languages.
    Upsample low-resource Indic examples to balance with English.
    """
    examples  = []
    label_set = set()

    def load_map(lang):
        """Returns indic -> english mapping."""
        p = os.path.join(base_dir, "sft_dataset", f"{lang}_map.json")
        if os.path.exists(p):
            raw = json.load(open(p, encoding="utf-8"))
            return {v: k for k, v in raw.items()}   # indic -> english
        return {}

    hi_inv  = load_map("hi")
    kn_inv  = load_map("kn")
    or_inv  = load_map("or")   # or_train uses English labels, so this is identity-like
    tcy_inv = load_map("tcy")  # tcy_val uses English labels too

    def add(data, inv_map=None, upsample=1):
        batch = []
        for d in data:
            for r in d["relationMentions"]:
                lbl = r["label"]
                if inv_map:
                    lbl = inv_map.get(lbl, lbl)
                prompt = make_prompt(d["sentText"], r["em1Text"], r["em2Text"])
                batch.append((prompt, lbl))
                label_set.add(lbl)
        # Upsample low-resource languages to balance with English
        examples.extend(batch * upsample)

    # English training data (large)
    en_path = os.path.join(base_dir, "en_sft_dataset", "train.jsonl")
    add(load_jsonl(en_path))

    # Hindi (small, ~200 examples, labels in Indic script -> normalise to English)
    hi_path = os.path.join(base_dir, "sft_dataset", "hi_train.jsonl")
    if os.path.exists(hi_path):
        add(load_jsonl(hi_path), hi_inv, upsample=5)

    # Kannada (small, ~200 examples)
    kn_path = os.path.join(base_dir, "sft_dataset", "kn_train.jsonl")
    if os.path.exists(kn_path):
        add(load_jsonl(kn_path), kn_inv, upsample=5)

    # Oriya (small, ~100 examples, labels are already in English)
    or_path = os.path.join(base_dir, "sft_dataset", "or_train.jsonl")
    if os.path.exists(or_path):
        # or_train labels are English; inv_map won't hurt (no indic values to map)
        add(load_jsonl(or_path), or_inv, upsample=8)

    # Tulu (small, ~100 examples, labels are already in English)
    for fname in ["tcy_train.jsonl", "tcy_val.jsonl"]:
        tcy_path = os.path.join(base_dir, "sft_dataset", fname)
        if os.path.exists(tcy_path):
            add(load_jsonl(tcy_path), tcy_inv, upsample=8)
            break  # use first found

    return examples, sorted(label_set)


# ── Main training ─────────────────────────────────────────────────────────────

def train(output_dir):
    base   = os.path.dirname(os.path.dirname(__file__))
    cuda   = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    print(f"Device: {device}")

    print("Loading data...")
    t0 = time.time()
    examples, label_list = build_examples(base)
    print(f"  {len(examples)} examples | {len(label_list)} labels | "
          f"loaded in {time.time()-t0:.1f}s")

    os.makedirs(output_dir, exist_ok=True)
    json.dump(label_list,
              open(os.path.join(output_dir, "labels.json"), "w"),
              ensure_ascii=False)

    # ── Tokenizer ──
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Model ──
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        torch_dtype=torch.float16 if cuda else torch.float32,
        device_map="auto",
    )

    # ── LoRA ──
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ── Dataset / DataLoader ──
    print("Building SFT dataset...")
    t0      = time.time()
    dataset = SFTDataset(examples, tokenizer)
    print(f"  {len(dataset)} valid examples built in {time.time()-t0:.1f}s")

    pad_id = tokenizer.pad_token_id
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_id),
        num_workers=2, pin_memory=cuda,
    )

    # ── Optimiser + scheduler ──
    device       = next(model.parameters()).device
    total_steps  = (len(loader) // GRAD_ACCUM) * EPOCHS
    warmup_steps = max(1, total_steps // 10)
    optimizer    = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR, weight_decay=0.01,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── Training loop ──
    model.train()
    print(f"\nStarting training — {EPOCHS} epochs | "
          f"{len(loader)} steps/epoch | "
          f"effective batch {BATCH_SIZE * GRAD_ACCUM} | "
          f"LR {LR}")

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        total_loss  = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(loader, 1):
            ids  = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            lbls = batch["labels"].to(device)

            out  = model(input_ids=ids, attention_mask=attn, labels=lbls)
            loss = out.loss / GRAD_ACCUM
            loss.backward()

            if step % GRAD_ACCUM == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, model.parameters()), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += out.loss.item()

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

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nModel saved to {output_dir}")


if __name__ == "__main__":
    train(sys.argv[1])