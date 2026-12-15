"""Inspect real token IDs and experiment with illustrative decoding scores."""
import argparse
import json
import math
from pathlib import Path

import tiktoken

DATA = Path(__file__).with_name("example-data.json")


def inspect_tokens(text, encoding):
    tokenizer = tiktoken.get_encoding(encoding)
    ids = tokenizer.encode_ordinary(text)
    assert tokenizer.decode(ids) == text
    return [(token, tokenizer.decode_single_token_bytes(token)) for token in ids]


def softmax(logits, temperature=1.0):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite.")
    if not logits or any(math.isnan(value) or value == math.inf for value in logits):
        raise ValueError("Pass finite scores, with optional negative infinity for masked positions.")
    highest = max(logits)
    if highest == -math.inf:
        raise ValueError("At least one position must be visible.")
    weights = [math.exp((value - highest) / temperature) for value in logits]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def causal_attention_row(query, keys, position):
    """Return one attention probability row, without mixing values."""
    if not query or not 0 <= position < len(keys):
        raise ValueError("Pass a nonempty query and a valid query position.")
    if any(len(key) != len(query) for key in keys):
        raise ValueError("Query and key dimensions must match.")
    scale = math.sqrt(len(query))
    logits = [math.fsum(a * b for a, b in zip(query, key)) / scale
              if index <= position else -math.inf for index, key in enumerate(keys)]
    return softmax(logits)


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default=data["prompt"])
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()
    print(f"Tokenizer: {data['encoding']}")
    for token, piece in inspect_tokens(args.text, data["encoding"]):
        print(f"{token:6}  {piece!r}")
    print("\nIllustrative next-token probabilities")
    logits = [math.log(row["weight"]) if row["weight"] else -math.inf for row in data["candidates"]]
    for row, probability in zip(data["candidates"], softmax(logits, args.temperature)):
        print(f"{row['token']!r:>12}  {probability:6.2%}")
    print("\nIllustrative causal attention row (position 1)")
    print([round(value, 4) for value in causal_attention_row([1, 0], [[1, 0], [0, 1], [1, 1]], 1)])


if __name__ == "__main__":
    main()
