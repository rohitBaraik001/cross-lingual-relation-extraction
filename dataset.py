def mark_entities(sent, e1, e2):
    """
    Insert entity markers around e1 and e2.
    Replaces the longer entity first to avoid partial-substring corruption.
    """
    if len(e1) >= len(e2):
        sent = sent.replace(e1, f"[E1] {e1} [/E1]", 1)
        sent = sent.replace(e2, f"[E2] {e2} [/E2]", 1)
    else:
        sent = sent.replace(e2, f"[E2] {e2} [/E2]", 1)
        sent = sent.replace(e1, f"[E1] {e1} [/E1]", 1)
    return sent


def format_input(sent, e1, e2):
    """Format a sentence + entity pair as a generation prompt."""
    return (
        f"Sentence: {sent}\n"
        f"Entity1: {e1}\n"
        f"Entity2: {e2}\n"
        f"Relation:"
    )
