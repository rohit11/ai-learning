# Technical notes

## Canonical terms

- **Parameter** — A learned number used in the network’s computations.
- **Token** — A unit in a tokenizer’s finite vocabulary.
- **Embedding** — A vector representation looked up by token ID.
- **Logit** — A score before softmax normalization.
- **Context window** — The token budget for the sequence the model processes.
- **Autoregressive generation** — Generation in which each new token depends on the sequence so far.

## What makes it large, language, and a model?

A language model estimates patterns in sequences. Generative models use those estimates to continue a prompt. Large usually refers to the scale of the network and the training effort. One historical example is GPT-3, a 175-billion-parameter autoregressive model. That figure describes a particular system. There is no parameter threshold that universally defines an LLM, and parameter count alone says little about which model is the best fit for a product.

During pretraining, the model sees token sequences and predicts the next token at many positions. The training objective penalizes low probability assigned to the observed next token. Optimizers change the model’s parameters to improve that objective. Modern assistants may go through additional instruction or preference training. At inference time, the prompt affects the current computation while the learned parameters generally stay fixed. A model can follow an example in your prompt for this request because the example is in context.

## A tokenizer turns a prompt into IDs

Computers begin with text. This pipeline represents it as a sequence of token IDs from the tokenizer’s vocabulary. A token might represent a word, a piece of a word, punctuation, or bytes that include a space. Leading whitespace matters. The substring “ India” can carry a different ID from “India”. Vocabulary design and the language of the input affect the number of tokens, so word counts are a poor substitute when budgeting requests.

The example you can run below uses OpenAI’s o200k_base vocabulary. It encodes the same question shown in the video. We inspect the bytes for each individual ID instead of assuming each token contains a full character. The combined IDs decode back to the question. These IDs belong to this particular vocabulary. A different tokenizer can segment the same string differently and assign different integers.

## Embeddings give the network numbers to work with

A token ID is an index. The embedding table stores a learned vector in each row, and the model reads the row for every token position. The resulting sequence of vectors is the network’s input representation. Nearby vectors can highlight meaningful patterns, although the relationship you observe depends on the model, the representation you inspect, and the distance metric.

The three-dimensional diagram is an illustration. Words such as doctor, physician, and hospital form one group in the drawing, and airplane and flight form another. A deployed model uses many more dimensions. Its input embedding is associated with a token, and later layers can make that position’s representation depend on context. One spelling can have different uses. In “river bank” and “bank loan”, a useful contextual representation can reflect different meanings.

## A transformer updates the positions in context

A decoder-only transformer repeatedly updates the representation at each position. Modern variants combine position information, attention, feed-forward layers, residual paths, and normalization in different ways. In causal self-attention, a given position can use itself and earlier positions. Future positions are masked. Multiple attention heads can learn different relationships over the sequence, while the feed-forward part transforms features at each position.

A common attention formulation builds queries, keys, and values from the current representations. A query scores each allowed key with a scaled dot product. Softmax turns the scores into weights, and the weights mix the value vectors. In the toy sentence about an animal crossing a street, the word “it” can attend to earlier tokens that help resolve the reference. The animation’s matrix is illustrative, and a single attention weight tells you only about one head’s computation.

For the mathematical demo, score a query and key by their dot product divided by the square root of the key dimension. Apply the causal mask before softmax. A blocked position gets probability zero. The exercise implements that probability row, which is only one part of attention. A full transformer also multiplies the row by the value matrix and applies other learned transformations.

## The decoder selects one token and starts again

The final representation at the current position becomes a vector of scores, or logits, over the vocabulary. Softmax converts the scores into a distribution. Temperature scales the logits before softmax. With the same logits, a lower positive temperature concentrates probability on the highest scores. A higher temperature flattens the distribution. Greedy decoding selects the highest-scoring token. A sampler can pick other tokens according to the distribution it is given.

The decoder appends the selected token and produces a new distribution for the longer sequence. “ New” can be selected before “ Delhi”. The loop continues until a stop condition, such as a special end token or an output limit. Implementations can cache earlier attention keys and values to reduce repeated computation. The emitted text feels continuous even though decoding proceeds in discrete steps. The example program uses hand-chosen logits to show the math. It does not run a language model or measure probabilities from a chatbot.

## Design around the failure modes

Imagine you are building an assistant for engineers who need the latest service runbook. A bare model may answer fluently with a command from an older system or invent the name of a dashboard. Give the application access to the current document through retrieval, and ask for an answer that cites the relevant section. Verify the cited document exists, confirm the passage supports the instruction, and treat missing evidence as its own response case. Retrieval can bring current information into context. It can also fetch stale or irrelevant material, so retrieval quality needs evaluation.

Reserve tokens for both the input and the expected output. Test a mix of long documents, unusual whitespace, non-English examples, and inputs near the configured limit. Record the model and tokenizer version with enough metadata to reproduce an evaluation. Keep decoding parameters explicit. A low temperature can make an answer more repeatable, while a separate groundedness check tests whether it is supported.

Build an evaluation set around actual work. For the runbook assistant, include a routine procedure, two documents with conflicting dates, and a query that the knowledge base cannot answer. Check the source, the exact operational instruction, and the fallback behavior. These checks are more revealing than reading a handful of impressive examples. The model produces a continuation. Your application determines what evidence, validation, and decision rules make that continuation useful.

## Replay the question from input to answer

Start with the exact question “What is the capital of India?” In the runnable exercise, the o200k_base tokenizer produces seven IDs: 4827, 382, 290, 9029, 328, 8405, and 30. Decoding recovers the original question, including its spaces and question mark. You can check that result locally by running the same example.

The animation then follows those IDs through embedding lookup, contextual processing in a transformer, and the loop that selects and appends one token at a time. “New Delhi” is the illustrated answer. The exercise verifies the tokenization and exact round trip. The generation stage explains how a model can continue text, and a reliable source is how you verify a factual answer.

To follow a single piece, look at the token for the space followed by India. Its vocabulary ID is 8405 in this exercise. The animation uses that ID to show an embedding table lookup. The displayed vector is illustrative. The token stays in its sequence position while the model updates its representation.

The decoding diagram shows the two passes separately. First, the illustrated decoder appends “ New”. With a longer context, it scores a new set of candidates and appends “ Delhi”. The candidate lists illustrate how a choice changes the input to the next prediction.

The notebook also runs the original question against the local Ollama model llama3.2:3b. In the recorded run, it returned “The capital of India is New Delhi.” A second prompt requested only the city name and returned “New Delhi”. These are outputs observed from the live test. The videos’ token selections explain the mechanism with a simplified example.

## References

- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) · Brown et al., 2020. Autoregressive language modeling, scale, and inference without weight updates.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · Vaswani et al., 2017. Model architecture, scaled dot-product attention, and causal masking in a decoder.
- [How to count tokens with tiktoken](https://cookbook.openai.com/examples/how_to_count_tokens_with_tiktoken) · OpenAI Cookbook. Inspecting real token IDs and safely decoding individual token bytes.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) · Lewis et al., 2020. Adding external retrieved information to a generation system.
