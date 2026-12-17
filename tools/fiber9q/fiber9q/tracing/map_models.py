"""Fixed checkpoint identities and display order for the four-way map comparison."""

STEPS = {"b3_6000": 6000, "b3_10000": 10000, "v2": 6000, "qual": None}
MODELS = tuple(STEPS)
LABELS = {
    "b3_6000": "B3-6000",
    "b3_10000": "B3-10000",
    "v2": "V2-6000",
    "qual": "Qual V2",
}


def validate(bindings):
    """Reject an accidental repeat, omitted checkpoint or a swapped B3 input."""
    if (
        set(bindings) != set(STEPS)
        or any(
            bindings[k]["step"] != step
            or bindings[k]["kind"] != ("qual" if k == "qual" else "fiber9q")
            for k, step in STEPS.items()
        )
        or any(
            len({b[field] for b in bindings.values()}) != len(STEPS)
            for field in ("checkpoint", "pin", "path")
        )
    ):
        raise ValueError("Expected four distinct checkpoints at the requested steps")
