# Training vs. Inference

Follow a delivery estimate from historical trips to a live prediction, then run both steps in Python.

## Learning objectives

- Trace how examples, loss, and an optimizer produce learned weights.
- Trace how a deployed model uses those weights to make a prediction on a new input.
- Separate a change in input or context from a change in model weights.

## Architecture

![Two parallel pipelines. Historical trip data feeds prediction, loss, and a feedback update in the training lane. The resulting weights feed the inference model, which turns a new trip into an estimated arrival time.](images/architecture.png)

Training updates weights. Inference uses the saved weights to predict a new trip.

[Technical notes](TECHNICAL.md) · [Exercises](EXERCISES.md)

## Install and run

Use Python 3.11 or newer. The example uses the standard library.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/delivery_minutes.py
python -m unittest discover -s examples -v
```

## Expected results

The illustrative fixture learns four minutes per kilometer and predicts twelve minutes for three kilometers.

## Guided notebooks

- [02 training vs inference](notebooks/02-training-vs-inference.ipynb)

Run the setup steps above if the package includes Python requirements. Open the notebook in Jupyter or VS Code from the GitHub package root. Follow the notes in order. To run the Python cells from a terminal, use the included runner.

```sh
python notebooks/run_notebook.py notebooks/02-training-vs-inference.ipynb
```

The terminal run skips optional model calls by default. Follow the notebook setup and pass `--live` after the notebook path to test its live model section.

## References

- [Machine Learning Glossary — ML Fundamentals](https://developers.google.com/machine-learning/glossary/fundamentals) · Google for Developers. Definitions of weights, training, inference, and training, validation, and test splits.
- [Linear Regression — Gradient Descent](https://developers.google.com/machine-learning/crash-course/linear-regression/gradient-descent) · Google Machine Learning Crash Course. How a gradient and learning rate determine an update to parameters.
- [Production ML Systems — Static versus Dynamic Inference](https://developers.google.com/machine-learning/crash-course/production-ml-systems/static-vs-dynamic-inference) · Google Machine Learning Crash Course. The design trade-off between storing precomputed predictions and computing them on demand.
- [Language Models Are Few-Shot Learners](https://openai.com/index/language-models-are-few-shot-learners/) · Tom B. Brown et al.. The authors used text demonstrations without gradient updates or fine-tuning during the reported tasks.
