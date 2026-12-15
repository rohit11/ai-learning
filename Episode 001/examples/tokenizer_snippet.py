"""Print the token IDs and byte pieces used in the episode."""
import json

from llm_demo import DATA, inspect_tokens


def main():
    lesson = json.loads(DATA.read_text(encoding="utf-8"))
    for token_id, piece in inspect_tokens(lesson["prompt"], lesson["encoding"]):
        print(token_id, piece)


if __name__ == "__main__":
    main()
