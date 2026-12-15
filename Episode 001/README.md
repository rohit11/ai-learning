# What Is a Large Language Model?

A developer’s guide to tokens, attention, and the loop behind a chatbot’s reply.

## Learning objectives

- Distinguish training from inference.
- Trace how text becomes tokens, vectors, and predictions.
- Explain attention, autoregressive generation, and practical limits.

## Architecture

![A chat prompt becomes token IDs and embeddings. The transformer processes context, output scores become probabilities, and the selected token is appended before the loop repeats.](images/architecture.png)

Attention updates context inside the transformer. The chosen token joins the sequence for the next pass.

[Technical notes](TECHNICAL.md) · [Exercises](EXERCISES.md)

## Install and run

Use Python 3.11 or newer. The first use downloads the public tokenizer vocabulary. Later runs reuse the local cache.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/llm_demo.py
python -m unittest discover -s examples -v
```

## Expected results

The question round trips exactly. At temperature 1, the illustrative weights are 72%, 17%, 7%, and 4%. A masked future key receives zero probability.

## Guided notebooks

- [01 what is an llm](notebooks/01-what-is-an-llm.ipynb)

Run the setup steps above if the package includes Python requirements. Open the notebook in Jupyter or VS Code from the GitHub package root. Follow the notes in order. To run the Python cells from a terminal, use the included runner.

```sh
python notebooks/run_notebook.py notebooks/01-what-is-an-llm.ipynb
```

The terminal run skips optional model calls by default. Follow the notebook setup and pass `--live` after the notebook path to test its live model section.

## References

- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) · Brown et al., 2020. Autoregressive language modeling, scale, and inference without weight updates.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · Vaswani et al., 2017. Model architecture, scaled dot-product attention, and causal masking in a decoder.
- [How to count tokens with tiktoken](https://cookbook.openai.com/examples/how_to_count_tokens_with_tiktoken) · OpenAI Cookbook. Inspecting real token IDs and safely decoding individual token bytes.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) · Lewis et al., 2020. Adding external retrieved information to a generation system.
