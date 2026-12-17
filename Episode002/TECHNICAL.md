# Technical notes

## Canonical terms

- **Training** — Fit model parameters using data and an objective.
- **Inference** — Use a model to produce an output for an input.
- **Loss** — A numerical measure of error under an objective.
- **Gradient** — The local rate of change of the loss with respect to model parameters.
- **Checkpoint** — A saved model state that can include learned weights.

## Training learns weights from known outcomes

Imagine you have a table of completed deliveries. It contains the distance the driver traveled and the time the trip took. Distance is the input feature, and the measured time is the target. A learning algorithm can use pairs like these to estimate how distance and time relate in this dataset. In the example below, there is only one adjustable number. It tells the model how many minutes to predict per kilometer.

A training step begins with a prediction under the current weights. The training loop compares that prediction with the target using a loss, such as the average of the squared errors. Squaring makes both early and late errors contribute positively and gives large misses more influence. The gradient tells the optimizer how the loss changes when a weight moves. The learning rate determines how far the update moves in response to that gradient. After updating the weights, the loop can make another prediction and evaluate it again.

That feedback loop is visible on the upper path. The prediction flows forward to the loss computation. The resulting update changes the model that produces the next training prediction. A deployed checkpoint usually comes from a chosen version of that model. A low loss on the historical rows tells you how well that version fits those rows. You still need a separate set of examples to estimate how well the candidate will work on trips it has never seen.

## Inference answers a new request

A new trip comes in with a distance but no measured trip time yet. The serving system prepares the input in the format the model expects. It then evaluates the model with learned weights from a selected version. The model produces an estimate during a forward pass. When another request arrives, that same model version can reuse its weights with a different input.

The saved weights connect the two lanes. The inference pipeline receives them through deployment, and it receives new inputs through requests or a batch job. These are distinct paths. A service can load a model once and serve many requests. Some products calculate predictions ahead of time and store them for quick lookup. Others calculate them on demand because the result depends on information that is only available when the request arrives. Either way, using the learned model to make a prediction is inference.

This distinction helps when debugging a product. Suppose a customer switches from walking to driving in a delivery scheduling interface. If the model already accepts travel mode, the service can pass the new value and recalculate the ETA. If the model was trained on driving trips only and has no input for travel mode, the team might need a different feature and a newly trained version. Checking what inputs the serving model actually receives helps you tell these situations apart.

## One weight, measured before and after

The Python exercise uses two synthetic trips. One kilometer took four minutes, and two kilometers took eight minutes. The model predicts distance times a weight, with no intercept. We initialize the weight at zero, so it begins by predicting zero minutes for both examples. That makes the gradient negative. With the learning rate chosen for this small fixture, one update moves the weight from zero to four minutes per kilometer.

The training function reads both the distances and their known times. It computes the average gradient across the rows and returns the updated weight. The prediction function takes a distance and a weight. When we pass three kilometers and the learned weight, it returns twelve minutes. Try passing five kilometers. The result becomes twenty minutes, while the same four-minute weight remains in use.

There are no libraries to install. Run the example and its tests from the teaching package. One test checks that the update reduces loss on the fixture, and the other checks the result for two new distances using the same learned value. The outputs are actual Python results computed from the synthetic scenario. A production ETA may depend on intersections, time of day, road closures, and pickup delays. Training on representative data and evaluating measured outcomes would be part of building an ETA people can rely on.

## The same distinction applies to language models

A language model also carries learned weights into inference. When you supply a prompt, the prompt affects the current computation. For example, two sample responses in the prompt might make the next reply follow a preferred format. The authors of the GPT-3 paper demonstrated this kind of behavior by giving the model instructions or demonstrations as text while keeping its weights fixed for those tasks.

This has a practical consequence for engineers. If an assistant should respond with the current delivery policy, you can put the relevant policy text in the request context. Updating that policy can improve replies after the application starts providing the new version. The deployed language model does not need a weight update for each policy change. If the team decides the underlying model should learn a new behavior across requests, training or fine-tuning can produce a separate model version for evaluation and rollout.

A serving application might keep conversation history or retrieve information from a database. That gives the model more context to work with later. It is useful to track the version of the model, the input it received, and the source material it used. When the application surprises you, these records help identify whether the weights, the context, or the last stage that formats the result changed.

## Use the boundary to diagnose a bad prediction

Start by reproducing the prediction with the input and model version the service actually used. A distance field might have been sent in miles while the model expects kilometers. Correcting the value can fix the request immediately. If the input is valid, compare predictions with measured outcomes once enough new trips are complete. Patterns in those errors can suggest a missing input, a shift in traffic, or a failure in how the system prepares the data.

Give each candidate model the same held-out evaluation and define what counts as a useful estimate before deciding to deploy it. Preserve the prior serving version so results can be compared consistently. The two lanes make the decision visible. In the training lane, the work changes model parameters. In the inference lane, the work applies a chosen set of parameters and turns the current input into an output.

## References

- [Machine Learning Glossary — ML Fundamentals](https://developers.google.com/machine-learning/glossary/fundamentals) · Google for Developers. Definitions of weights, training, inference, and training, validation, and test splits.
- [Linear Regression — Gradient Descent](https://developers.google.com/machine-learning/crash-course/linear-regression/gradient-descent) · Google Machine Learning Crash Course. How a gradient and learning rate determine an update to parameters.
- [Production ML Systems — Static versus Dynamic Inference](https://developers.google.com/machine-learning/crash-course/production-ml-systems/static-vs-dynamic-inference) · Google Machine Learning Crash Course. The design trade-off between storing precomputed predictions and computing them on demand.
- [Language Models Are Few-Shot Learners](https://openai.com/index/language-models-are-few-shot-learners/) · Tom B. Brown et al.. The authors used text demonstrations without gradient updates or fine-tuning during the reported tasks.
