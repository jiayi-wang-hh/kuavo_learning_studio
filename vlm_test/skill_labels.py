"""Shared single-token vocabulary. No model, ROS or robot imports."""
SKILL_LABELS = ('normal', 'front', 'multi', 'right')
FAILURE_LABELS = SKILL_LABELS[1:]


def validate_labels(labels):
    if not isinstance(labels, (list, tuple)) or tuple(labels) not in (SKILL_LABELS, ('normal','fallen')):
        raise ValueError(f'Expected package vocabulary or ordered normal/fallen vocabulary')
    return tuple(labels)


def one_token_ids(tokenizer, labels):
    labels = validate_labels(labels)
    ids = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
    ids = [getattr(tokens, 'ids', tokens) for tokens in ids]  # native Tokenizer / Transformers tokenizer
    if any(len(tokens) != 1 for tokens in ids) or len({tokens[0] for tokens in ids}) != len(labels):
        raise ValueError('Every skill label must have a distinct single tokenizer token')
    return [tokens[0] for tokens in ids]
