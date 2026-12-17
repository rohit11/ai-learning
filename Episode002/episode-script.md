# Narration transcript

## Where did that ETA come from?

How does a delivery app estimate your arrival time before the trip even starts?

The app can learn from past trips where it already knows how long the delivery took. For your trip, the actual time is still in the future.

That gives the model two different jobs. First it learns a pattern. Then it uses that pattern. Let’s follow both paths.

## Follow both pipelines

Start on the training lane. Each past trip gives us a distance and a measured delivery time. In this simplified example, distance is our only input.

The model makes a prediction for each trip. We compare it with the measured time. A loss function turns those errors into a number the training loop can work with.

The optimizer uses the gradient of that loss to adjust the weights. Then training runs another prediction and scores it again. The loop is what lets the model improve on the examples.

When we have a version worth serving, we save its learned weights. Think of that file as a snapshot of the settings the model learned.

Now switch to inference. A new trip comes in. We have the distance, and this time we’re trying to find out how long it will take.

We turn that distance into the input the model expects. In this example, it is just a number in kilometers.

The serving model loads a saved version of the weights. It runs the prepared input through the model. We call that a forward pass.

Out comes a predicted time. The request can change the prediction, while the deployed weights stay fixed.

## Train once, predict for a new trip

Here is a tiny Python model. It starts with a weight of zero. The training function makes one update using two made-up delivery trips. That moves the weight to four minutes per kilometer.

Inference takes a new distance of three kilometers and multiplies it by that learned weight. There is no measured delivery time yet.

The program prints twelve minutes. A longer trip gives a different estimate with exactly the same weight. Real delivery systems need more information than distance.

## What changes in production?

In a delivery system, engineers can train a new version on newer trips when traffic patterns change. The team can evaluate that version and decide when to roll it out.

The same split applies to language models. A prompt can give a chatbot an example to follow right now. That example changes the context for the reply. Ordinary inference still uses the deployed weights.

The model may still be wrong. If predictions become less useful, collect evidence and test what changed. Better inputs, better data, or a new model version solve different problems.

## Debug the estimate

Suppose the delivery estimate suddenly doubles. Before you retrain anything, check what the service actually received. A simple unit mix-up can make a good model look broken.

If the inputs are fine, compare predictions with completed trips. If the errors keep growing as traffic changes, test whether a model trained on newer examples does better.

## Three things to remember

Training learns patterns by updating the model's weights.

Inference uses those weights to make predictions on new inputs.

A new input can change the answer while the deployed weights stay fixed.
