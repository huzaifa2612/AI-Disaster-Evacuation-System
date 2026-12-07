import numpy as np


class SimpleRNN:
    def __init__(self, inputs=2, hidden=4, seed=42):
        rng = np.random.default_rng(seed)

        self.params = {
            "Wx": rng.normal(0, 0.2, (inputs, hidden)),
            "Wh": rng.normal(0, 0.2, (hidden, hidden)),
            "bh": np.zeros(hidden),
            "Wy": rng.normal(0, 0.2, (hidden, 1)),
            "by": np.zeros(1),
        }

    def forward(self, X):
        p = self.params

        # Har independent sequence ki memory zero se shuru.
        states = [np.zeros((len(X), len(p["bh"])))]

        for step in range(X.shape[1]):
            h = np.tanh(
                X[:, step, :] @ p["Wx"]
                + states[-1] @ p["Wh"]
                + p["bh"]
            )
            states.append(h)

        prediction = (
            states[-1] @ p["Wy"] + p["by"]
        ).ravel()

        return prediction, states

    def predict(self, X):
        return self.forward(X)[0]

    def loss_and_gradients(self, X, y):
        prediction, states = self.forward(X)

        error = prediction - y
        loss = float(np.mean(error ** 2))

        gradients = {
            name: np.zeros_like(value)
            for name, value in self.params.items()
        }

        output_error = (2 * error / len(y))[:, None]

        gradients["Wy"] = states[-1].T @ output_error
        gradients["by"] = output_error.sum(axis=0)

        hidden_error = output_error @ self.params["Wy"].T

        # Backpropagation Through Time: last step se peechay jao.
        for step in reversed(range(X.shape[1])):
            change = hidden_error * (
                1 - states[step + 1] ** 2
            )

            gradients["Wx"] += X[:, step, :].T @ change
            gradients["Wh"] += states[step].T @ change
            gradients["bh"] += change.sum(axis=0)

            hidden_error = change @ self.params["Wh"].T

        return loss, gradients

    def train_step(self, X, y, learning_rate=0.01):
        loss, gradients = self.loss_and_gradients(X, y)

        # Bohat bari weight correction ko limit karo.
        norm = np.sqrt(
            sum(
                np.sum(value ** 2)
                for value in gradients.values()
            )
        )
        scale = min(
            1.0,
            5.0 / max(float(norm), 1e-12),
        )

        for name in self.params:
            self.params[name] -= (
                learning_rate * scale * gradients[name]
            )

        return loss

    def gradient_check(self, X, y, epsilon=1e-5):
        _, gradients = self.loss_and_gradients(X, y)
        largest_error = 0.0

        for name, weights in self.params.items():
            for index in np.ndindex(weights.shape):
                original = weights[index]

                try:
                    weights[index] = original + epsilon
                    plus = self.loss_and_gradients(X, y)[0]

                    weights[index] = original - epsilon
                    minus = self.loss_and_gradients(X, y)[0]
                finally:
                    weights[index] = original

                numerical = (plus - minus) / (2 * epsilon)

                difference = abs(
                    numerical - gradients[name][index]
                )
                largest_error = max(
                    largest_error,
                    difference,
                )

        return largest_error


if __name__ == "__main__":
    # Sirf maths check: 6 examples, 5 past steps, 2 inputs.
    rng = np.random.default_rng(7)
    X = rng.normal(size=(6, 5, 2))
    y = 0.3 * X[:, -1, 0] + 0.2 * X[:, -2, 1]

    model = SimpleRNN()

    error = model.gradient_check(X, y)
    assert np.isfinite(error) and error < 1e-6

    print("RNN backpropagation check: PASS")

    before = model.loss_and_gradients(X, y)[0]
    model.train_step(X, y)
    after = model.loss_and_gradients(X, y)[0]

    assert after < before

    print(f"Loss before: {before:.6f}")
    print(f"Loss after:  {after:.6f}")
    print("One RNN learning step: PASS")
    print("Sequence dataset training has not run yet.")