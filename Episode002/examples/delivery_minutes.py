"""An illustrative delivery model with one trainable weight."""
from statistics import mean

EXAMPLES = ((1.0, 4.0), (2.0, 8.0))
NEW_DISTANCE = 3.0


def predict(distance, weight):
    return distance * weight


def train(weight, rows, learning_rate):
    gradient = mean(2 * km * (predict(km, weight) - minutes) for km, minutes in rows)
    return weight - learning_rate * gradient


def main():
    initial = 0.0
    learned = train(initial, EXAMPLES, 0.2)
    eta = predict(NEW_DISTANCE, learned)
    print(f"Weight: {initial:g} -> {learned:g} min/km")
    print(f"New trip: {NEW_DISTANCE:g} km -> {eta:g} min")


if __name__ == "__main__":
    main()
