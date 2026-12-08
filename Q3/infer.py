import sys, os, time, json, warnings, random
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torch")

import torch
from collections import defaultdict
from utils import load_jsonl, save_jsonl

MODEL = os.environ.get("Q3_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
K_SHOTS = 8

# ── System prompt now includes the full English ontology so the model knows
#    exactly what strings are valid. This is the single biggest lever for
#    pushing predictions away from "NA". ──────────────────────────────────────
BASE_SYSTEM_PROMPT = (
    "You are a relation extraction assistant. "
    "Given a sentence and two entities, output ONLY the relation label — "
    "a single string from the ontology listed below — or NA if no relation holds. "
    "Do not output any explanation, punctuation, or extra text. "
    "Output exactly one label per entity pair.\n\n"
    "Valid relation labels (English ontology):\n{ontology}"
)


# ── Label map utilities ───────────────────────────────────────────────────────

def load_label_map(base_dir, lang):
    """en_label -> indic_label, or None for English/or/tcy."""
    if lang in ("en", "or", "tcy"):
        return None
    p = os.path.join(base_dir, "sft_dataset", f"{lang}_map.json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    return None


def load_inverse_map(base_dir, lang):
    """indic_label -> en_label."""
    if lang in ("en", "or", "tcy"):
        return {}
    p = os.path.join(base_dir, "sft_dataset", f"{lang}_map.json")
    if os.path.exists(p):
        raw = json.load(open(p, encoding="utf-8"))
        return {v: k for k, v in raw.items()}
    return {}


# ── Demo pool ─────────────────────────────────────────────────────────────────

def load_demo_pool(base_dir, lang):
    """
    Returns list of (sentText, em1, em2, en_label).
    Uses target-language labelled data first, supplements with English.
    Demos always carry the EN label so we can look up the map at prompt time.
    """
    lang_files = {
        "hi":  ("sft_dataset/hi_train.jsonl", "hi"),
        "kn":  ("sft_dataset/kn_train.jsonl", "kn"),
        "or":  ("sft_dataset/or_train.jsonl", "or"),
        "tcy": ("sft_dataset/tcy_val.jsonl",  "tcy"),
    }

    pool = []
    if lang in lang_files:
        rel_path, map_lang = lang_files[lang]
        fp      = os.path.join(base_dir, rel_path)
        inv_map = load_inverse_map(base_dir, map_lang)
        if os.path.exists(fp):
            for d in load_jsonl(fp):
                for r in d["relationMentions"]:
                    # Always convert to EN label for the pool
                    lbl = inv_map.get(r["label"], r["label"])
                    pool.append((d["sentText"], r["em1Text"], r["em2Text"], lbl))

    # Stratified English supplement — up to 10 per relation type
    en_by_label = defaultdict(list)
    en_path = os.path.join(base_dir, "en_sft_dataset", "train.jsonl")
    if os.path.exists(en_path):
        for d in load_jsonl(en_path):
            for r in d["relationMentions"]:
                en_by_label[r["label"]].append(
                    (d["sentText"], r["em1Text"], r["em2Text"], r["label"]))
        for lbl, items in en_by_label.items():
            pool.extend(items[:10])

    return pool


def collect_en_labels(base_dir):
    """Collect the full English label ontology from the English training set."""
    labels = set()
    en_path = os.path.join(base_dir, "en_sft_dataset", "train.jsonl")
    if os.path.exists(en_path):
        for d in load_jsonl(en_path):
            for r in d["relationMentions"]:
                labels.add(r["label"])
    labels.add("NA")
    return sorted(labels)


# ── Demo selection ────────────────────────────────────────────────────────────

def select_demos_stratified(pool, k):
    by_label = defaultdict(list)
    for item in pool:
        by_label[item[3]].append(item)
    selected, labels = [], list(by_label.keys())
    random.shuffle(labels)
    for lbl in (labels * (k // max(len(labels), 1) + 1)):
        if len(selected) >= k:
            break
        if by_label[lbl]:
            selected.append(random.choice(by_label[lbl]))
    return selected[:k]


def try_faiss_retrieval(pool, test_sent, k):
    """TF-IDF + FAISS cosine retrieval; falls back to stratified sampling."""
    try:
        import faiss
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer

        pool_sents = [p[0] for p in pool]
        vec  = TfidfVectorizer(max_features=8192, sublinear_tf=True)
        mat  = vec.fit_transform(pool_sents + [test_sent]).toarray().astype("float32")
        pvec, qvec = mat[:-1], mat[-1:]
        faiss.normalize_L2(pvec); faiss.normalize_L2(qvec)
        idx = faiss.IndexFlatIP(pvec.shape[1])
        idx.add(pvec)
        _, idxs = idx.search(qvec, min(k, len(pool)))
        return [pool[i] for i in idxs[0]]
    except Exception:
        return select_demos_stratified(pool, k)


# ── Prompt building ───────────────────────────────────────────────────────────

def build_prompts_for_example(d, demos, tokenizer, label_map, system_prompt):
    """
    One prompt per relation mention.
    - Demo assistant turns always use the TARGET-LANGUAGE label (via label_map).
    - The system prompt lists the English ontology so the model is anchored.
    - For or/tcy (no label_map) the model must predict English labels directly.
    """
    prompts = []
    for r in d["relationMentions"]:
        messages = [{"role": "system", "content": system_prompt}]
        for sent, em1, em2, en_lbl in demos:
            # Show target-language label in demo so model learns the mapping
            demo_lbl = label_map.get(en_lbl, en_lbl) if label_map else en_lbl
            messages.append({"role": "user", "content":
                              f"Sentence: {sent}\nEntity1: {em1}\nEntity2: {em2}\nRelation:"})
            messages.append({"role": "assistant", "content": demo_lbl})

        messages.append({"role": "user", "content":
                          f"Sentence: {d['sentText']}\n"
                          f"Entity1: {r['em1Text']}\n"
                          f"Entity2: {r['em2Text']}\nRelation:"})

        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        prompts.append((prompt, r["em1Text"], r["em2Text"]))
    return prompts


# ── Label matching ────────────────────────────────────────────────────────────

def best_label_match(raw_text, label_list):
    """
    Match model output against a list of valid labels.
    label_list should be the TARGET-LANGUAGE labels (or EN for or/tcy).
    """
    raw = raw_text.strip().split("\n")[0].strip()
    # Exact match
    if raw in label_list:
        return raw
    # Case-insensitive exact
    raw_lower = raw.lower()
    for lbl in label_list:
        if lbl.lower() == raw_lower:
            return lbl
    # Substring: label appears inside raw output
    matched = [lbl for lbl in label_list if lbl.lower() in raw_lower]
    if matched:
        return max(matched, key=len)
    # Reverse substring: raw output appears inside a label
    matched2 = [lbl for lbl in label_list if raw_lower in lbl.lower() and raw_lower]
    if matched2:
        return max(matched2, key=len)
    return "NA"


# ── Generation backends ───────────────────────────────────────────────────────

def generate_with_vllm(llm, prompts, params):
    outputs = llm.generate(prompts, params)
    return [o.outputs[0].text for o in outputs]


def generate_with_hf(model, tokenizer, prompts, device, max_new_tokens=30):
    """Fallback when vLLM is not available."""
    results = []
    model.eval()
    for prompt in prompts:
        inp = tokenizer(prompt, return_tensors="pt",
                        truncation=True, max_length=3072).to(device)
        with torch.no_grad():
            out = model.generate(
                **inp, max_new_tokens=max_new_tokens,
                do_sample=False, temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = out[0][inp["input_ids"].shape[1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        results.append(text.strip().split("\n")[0].strip())
    return results


# ── Main inference ────────────────────────────────────────────────────────────

def infer(lang, test_file, output_dir):
    from transformers import AutoTokenizer

    base = os.path.dirname(os.path.dirname(__file__))

    label_map  = load_label_map(base, lang)    # en -> indic  (None for en/or/tcy)
    demo_pool  = load_demo_pool(base, lang)
    en_labels  = collect_en_labels(base)       # full EN ontology

    # Build the target-language label list for best_label_match.
    # For hi/kn: use the indic labels. For or/tcy/en: use EN labels.
    if label_map:
        target_labels = [label_map.get(l, l) for l in en_labels]
    else:
        target_labels = en_labels

    # Embed the English ontology in the system prompt so the model is anchored
    ontology_str  = "\n".join(en_labels)
    system_prompt = BASE_SYSTEM_PROMPT.format(ontology=ontology_str)

    # ── Try vLLM first, fall back to HuggingFace ──
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    use_vllm  = False
    llm       = None
    hf_model  = None
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        from vllm import LLM, SamplingParams
        print("Loading model with vLLM...")
        llm      = LLM(model=MODEL, dtype="float16", max_model_len=8192)
        params   = SamplingParams(temperature=0.0, max_tokens=30,
                                  stop=["\n", "<|eot_id|>"])
        use_vllm = True
        print("Using vLLM for inference.")
    except ImportError:
        print("vLLM not found — using HuggingFace Transformers fallback.")
        from transformers import AutoModelForCausalLM
        hf_model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )

    data    = load_jsonl(test_file)
    outputs = []
    t0      = time.time()

    print(f"Running inference on {len(data)} examples (lang={lang})...")
    print(f"  label_map present: {label_map is not None} | "
          f"target labels: {len(target_labels)} | demo pool: {len(demo_pool)}")

    for idx, d in enumerate(data, 1):
        demos         = try_faiss_retrieval(demo_pool, d["sentText"], K_SHOTS)
        prompt_tuples = build_prompts_for_example(
            d, demos, tokenizer, label_map, system_prompt)
        prompts  = [pt[0] for pt in prompt_tuples]
        em_pairs = [(pt[1], pt[2]) for pt in prompt_tuples]

        if prompts:
            if use_vllm:
                raw_preds = generate_with_vllm(llm, prompts, params)
            else:
                raw_preds = generate_with_hf(hf_model, tokenizer, prompts, device)
        else:
            raw_preds = []

        rels = []
        for (em1, em2), raw in zip(em_pairs, raw_preds):
            # Match against the target-language label list
            pred_label = best_label_match(raw, target_labels)

            # ── For hi/kn: model should output an indic label because demos
            #    show indic labels.  If it fell back to an EN label anyway,
            #    map it through label_map so the output file is always indic. ──
            if label_map and pred_label in en_labels and pred_label != "NA":
                pred_label = label_map.get(pred_label, pred_label)

            rels.append({"em1Text": em1, "em2Text": em2, "label": pred_label})

        outputs.append({
            "articleId":        d.get("articleId", ""),
            "sentId":           d.get("sentId", ""),
            "sentText":         d["sentText"],
            "relationMentions": rels,
        })

        if idx % 50 == 0:
            elapsed = time.time() - t0
            eta     = elapsed / idx * (len(data) - idx)
            print(f"  {idx}/{len(data)} | elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"Q3_{lang}.jsonl")
    save_jsonl(outputs, out_path)
    print(f"Saved {len(outputs)} predictions → {out_path} | "
          f"total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    infer(sys.argv[1], sys.argv[2], sys.argv[3])