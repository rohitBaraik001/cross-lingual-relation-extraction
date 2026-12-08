import sys, os, time, json, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torch")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig
from utils import load_jsonl, save_jsonl

BATCH_SIZE = 32


def make_prompt(sent, e1, e2):
    """Must exactly match the prompt format used during training."""
    return (
        f"Sentence: {sent}\n"
        f"Entity1: {e1}\n"
        f"Entity2: {e2}\n"
        f"Relation:"
    )


def best_label_match(raw_text, label_list):
    """
    Match generated text to the closest valid label.
    1. Exact match
    2. Case-insensitive exact match
    3. Longest substring match
    4. NA fallback
    """
    raw = raw_text.strip()
    if raw.startswith(" "):
        raw = raw[1:]
    if raw in label_list:
        return raw
    raw_lower = raw.lower()
    for lbl in label_list:
        if lbl.lower() == raw_lower:
            return lbl
    matched = [lbl for lbl in label_list if lbl.lower() in raw_lower]
    if matched:
        return max(matched, key=len)
    return "NA"


def load_label_map(base_dir, lang):
    """
    Only hi and kn reference files use Indic script labels.
    en, or, tcy reference files use English labels — no mapping needed.
    """
    if lang not in ("hi", "kn"):
        return None
    p = os.path.join(base_dir, "sft_dataset", f"{lang}_map.json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    return None


def infer(lang, test_file, output_dir):
    base   = os.path.dirname(os.path.dirname(__file__))
    cuda   = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(output_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Left-padding required for correct batched generation with causal LM
    tokenizer.padding_side = "left"

    # Load base model from original model name then apply saved LoRA
    peft_config = PeftConfig.from_pretrained(output_dir)
    base_model  = AutoModelForCausalLM.from_pretrained(
        peft_config.base_model_name_or_path,
        dtype=torch.float16 if cuda else torch.float32,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, output_dir)
    model.eval()

    label_list = json.load(open(os.path.join(output_dir, "labels.json")))
    label_map  = load_label_map(base, lang)

    data = load_jsonl(test_file)
    t0   = time.time()
    print(f"Loaded {len(data)} sentences from {test_file}")

    # Build flat list of all (sentence_idx, rel_idx, prompt, em1, em2)
    all_items = []
    for sidx, d in enumerate(data):
        for ridx, r in enumerate(d["relationMentions"]):
            prompt = make_prompt(d["sentText"], r["em1Text"], r["em2Text"])
            all_items.append((sidx, ridx, prompt, r["em1Text"], r["em2Text"]))

    print(f"Total relation pairs to predict: {len(all_items)}")
    print(f"Batch size: {BATCH_SIZE} — "
          f"estimated batches: {(len(all_items) + BATCH_SIZE - 1) // BATCH_SIZE}")

    # Batched generation — much faster than one-by-one
    results = {}

    for i in range(0, len(all_items), BATCH_SIZE):
        chunk   = all_items[i : i + BATCH_SIZE]
        prompts = [c[2] for c in chunk]

        inp = tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        ).to(device)

        with torch.no_grad():
            generated = model.generate(
                **inp,
                max_new_tokens=15,   # labels are short e.g. /location/location/contains
                do_sample=False,     # greedy — deterministic and fast
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

        prompt_len = inp["input_ids"].shape[1]
        for j, (sidx, ridx, _, em1, em2) in enumerate(chunk):
            new_tokens = generated[j][prompt_len:]
            raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True)
            en_label   = best_label_match(raw_output, label_list)
            pred_label = (label_map[en_label]
                          if label_map and en_label in label_map
                          else en_label)
            results[(sidx, ridx)] = (em1, em2, pred_label)

        done    = min(i + BATCH_SIZE, len(all_items))
        elapsed = time.time() - t0
        if (i // BATCH_SIZE) % 5 == 0:
            eta = elapsed / done * (len(all_items) - done) if done > 0 else 0
            print(f"  {done}/{len(all_items)} pairs | "
                  f"elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

    # Reconstruct output in original sentence order
    outputs = []
    for sidx, d in enumerate(data):
        rels = []
        for ridx in range(len(d["relationMentions"])):
            em1, em2, pred_label = results[(sidx, ridx)]
            rels.append({
                "em1Text": em1,
                "em2Text": em2,
                "label":   pred_label,
            })
        outputs.append({
            "articleId":        d.get("articleId", ""),
            "sentId":           d.get("sentId", ""),
            "sentText":         d["sentText"],
            "relationMentions": rels,
        })

    # Output filename: Q2_<lang>.jsonl as required by assignment
    save_jsonl(outputs, os.path.join(output_dir, f"Q2_{lang}.jsonl"))
    print(f"Done — saved {len(outputs)} predictions | "
          f"total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    infer(sys.argv[1], sys.argv[2], sys.argv[3])
