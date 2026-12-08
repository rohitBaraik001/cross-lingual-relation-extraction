import json


def load_jsonl(path):
    """
    Load a JSONL file. Handles both:
      - True JSONL : one JSON object per line  (English data)
      - Multi-line : pretty-printed objects concatenated (Indic data)
    Returns a list of dicts.
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # Try standard one-object-per-line JSONL first
    lines   = [l.strip() for l in text.splitlines() if l.strip()]
    objects = []
    valid   = True
    for line in lines:
        try:
            objects.append(json.loads(line))
        except json.JSONDecodeError:
            valid = False
            break
    if valid and objects:
        return objects

    # Fallback: stream-parse concatenated multi-line JSON objects
    decoder = json.JSONDecoder()
    pos     = 0
    objects = []
    while pos < len(text):
        chunk    = text[pos:]
        stripped = chunk.lstrip()
        if not stripped:
            break
        try:
            obj, idx = decoder.raw_decode(stripped)
            pos     += (len(chunk) - len(stripped)) + idx
            objects.append(obj)
        except json.JSONDecodeError:
            break
    return objects


def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
