import sys, os, time, json, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torch")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig
from utils import load_jsonl, save_jsonl
from dataset import mark_entities

E1_OPEN  = "[E1]";  E1_CLOSE = "[/E1]"
E2_OPEN  = "[E2]";  E2_CLOSE = "[/E2]"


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

    # Load tokenizer from saved output dir
    tokenizer = AutoTokenizer.from_pretrained(output_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load original base model then apply LoRA — avoids embedding size mismatch
    peft_config = PeftConfig.from_pretrained(output_dir)
    base_model  = AutoModelForCausalLM.from_pretrained(
        peft_config.base_model_name_or_path,
        dtype=torch.float16 if cuda else torch.float32,
        device_map="auto",
    )
    # Must resize to match the tokenizer that had special tokens added during training
    base_model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(base_model, output_dir)
    model.eval()

    label_list = json.load(open(os.path.join(output_dir, "labels.json")))
    classifier = torch.nn.Linear(
        model.config.hidden_size * 2, len(label_list)).to(device)
    classifier.load_state_dict(
        torch.load(os.path.join(output_dir, "classifier.pt"),
                   map_location=device, weights_only=True))
    classifier.eval()

    # Only map to Indic script for hi and kn — or/tcy use English labels
    label_map = load_label_map(base, lang)

    e1_o = tokenizer.convert_tokens_to_ids(E1_OPEN)
    e1_c = tokenizer.convert_tokens_to_ids(E1_CLOSE)
    e2_o = tokenizer.convert_tokens_to_ids(E2_OPEN)
    e2_c = tokenizer.convert_tokens_to_ids(E2_CLOSE)

    data    = load_jsonl(test_file)
    outputs = []
    t0      = time.time()
    print(f"Loaded {len(data)} sentences from {test_file}")

    with torch.no_grad():
        for idx, d in enumerate(data, 1):
            rels = []
            for r in d["relationMentions"]:
                text = mark_entities(d["sentText"], r["em1Text"], r["em2Text"])
                inp  = tokenizer(text, return_tensors="pt",
                                 truncation=True, max_length=256).to(device)

                out    = model(**inp, output_hidden_states=True)
                hidden = get_entity_span_rep(
                    out.hidden_states[-1].float(), inp["input_ids"],
                    e1_o, e1_c, e2_o, e2_c)
                logits   = classifier(hidden)
                en_label = label_list[torch.argmax(logits).item()]

                pred_label = (label_map[en_label]
                              if label_map and en_label in label_map
                              else en_label)
                rels.append({"em1Text": r["em1Text"],
                             "em2Text": r["em2Text"],
                             "label":   pred_label})

            outputs.append({
                "articleId":        d.get("articleId", ""),
                "sentId":           d.get("sentId", ""),
                "sentText":         d["sentText"],
                "relationMentions": rels,
            })

            if idx % 100 == 0:
                print(f"  Processed {idx}/{len(data)} | "
                      f"{time.time()-t0:.1f}s elapsed")

    # Output filename: Q1_<lang>.jsonl as required by assignment
    save_jsonl(outputs, os.path.join(output_dir, f"Q1_{lang}.jsonl"))
    print(f"Done — saved {len(outputs)} predictions | "
          f"total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    infer(sys.argv[1], sys.argv[2], sys.argv[3])
