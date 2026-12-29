"""The tokenizer of the model being trained, loaded once."""


def _get_tokenizer(model_path: str | None = None):
    """Return a tokenizer for ``model_path``, or None if there is none.

    It has to come from the model path: models are built with ``from_config``
    and carry no tokenizer attribute.
    """
    tok = getattr(_get_tokenizer, "_instance", None)
    if tok is not None:
        return tok
    if not model_path:
        return None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except Exception as e:
        print(f"  [warn] no tokenizer for {model_path}: {type(e).__name__}")
        return None
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    _set_tokenizer(tok)
    return tok


def _set_tokenizer(tok):
    _get_tokenizer._instance = tok
