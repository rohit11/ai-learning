"""Show a real tokenizer pass using the question supplied on stdin."""
import json
import sys

import tiktoken


def main():
    example = json.load(sys.stdin)
    tokenizer = tiktoken.get_encoding(example["encoding"])
    ids = tokenizer.encode_ordinary(example["text"])
    print("Token IDs:", ids)
    print("Exact round trip:", tokenizer.decode(ids) == example["text"])


if __name__ == "__main__":
    main()
