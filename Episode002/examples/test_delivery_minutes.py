import unittest

from delivery_minutes import EXAMPLES, NEW_DISTANCE, predict, train


class DeliveryMinutesTests(unittest.TestCase):
    def test_training_reduces_loss_on_fixture(self):
        def loss(weight):
            return sum((predict(km, weight) - minutes)**2 for km, minutes in EXAMPLES)

        learned = train(0.0, EXAMPLES, 0.2)
        self.assertEqual(learned, 4.0)
        self.assertLess(loss(learned), loss(0.0))

    def test_inference_uses_the_same_weight_for_new_inputs(self):
        learned = train(0.0, EXAMPLES, 0.2)
        self.assertEqual(predict(NEW_DISTANCE, learned), 12.0)
        self.assertEqual(predict(5.0, learned), 20.0)
        self.assertEqual(learned, 4.0)
