import numpy as np


class SimpleANN:
    def __init__(self, inputs, hidden=4, outputs=3, seed=42):
        rng = np.random.default_rng(seed)

        # Weights connections ki strength hain; biases extra adjustment.
        self.params = {
            "W1": rng.normal(0, 1 / np.sqrt(inputs), (inputs, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, 1 / np.sqrt(hidden), (hidden, outputs)),
            "b2": np.zeros(outputs),
        }

    def forward(self, X):
        p = self.params

        # Input -> hidden layer -> output layer.
        hidden = np.tanh(X @ p["W1"] + p["b1"])
        scores = hidden @ p["W2"] + p["b2"]

        # Numerically stable softmax calculation.
        scores = scores - scores.max(axis=1, keepdims=True)
        log_probs = scores - np.log(
            np.exp(scores).sum(axis=1, keepdims=True)
        )

        return hidden, log_probs

    def predict_proba(self, X):
        return np.exp(self.forward(X)[1])

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def loss_and_gradients(self, X, y):
        hidden, log_probs = self.forward(X)
        n = len(y)

        # Cross-entropy loss: prediction ki ghalti ka measure.
        loss = -log_probs[np.arange(n), y].mean()

        output_error = np.exp(log_probs)
        output_error[np.arange(n), y] -= 1
        output_error /= n

        # Backpropagation: error hidden layer tak wapas bhejo.
        hidden_error = (
            output_error @ self.params["W2"].T
        ) * (1 - hidden ** 2)

        gradients = {
            "W1": X.T @ hidden_error,
            "b1": hidden_error.sum(axis=0),
            "W2": hidden.T @ output_error,
            "b2": output_error.sum(axis=0),
        }

        return float(loss), gradients

    def train_step(self, X, y, learning_rate=0.05):
        loss, gradients = self.loss_and_gradients(X, y)

        # Error kam karne ke liye weights adjust karo.
        for name in self.params:
            self.params[name] -= learning_rate * gradients[name]

        return loss

    def gradient_check(self, X, y, epsilon=1e-5):
        _, gradients = self.loss_and_gradients(X, y)
        largest_error = 0.0

        # Numerical calculation se backpropagation verify karo.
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
                error = abs(numerical - gradients[name][index])
                largest_error = max(largest_error, error)

        return largest_error


if __name__ == "__main__":
    import json
    from pathlib import Path
    from sklearn.preprocessing import StandardScaler
    from generate_ml_data import FEATURES, LABELS
    from train_classifiers import load_split

    root = Path(__file__).resolve().parent

    metadata = json.loads(
        (root / "ml_data" / "metadata.json").read_text(encoding="utf-8")
    )
    train = load_split("train", metadata)

    scaler = StandardScaler()
    X = scaler.fit_transform(train[FEATURES])

    # Low, Medium, High ko numerical class IDs mein badlo.
    y = train["risk_class"].map(
        {label: index for index, label in enumerate(LABELS)}
    ).to_numpy(dtype=int)

    # Sirf 12 training examples par calculation check.
    X, y = X[:12], y[:12]

    model = SimpleANN(
        inputs=len(FEATURES),
        outputs=len(LABELS),
    )

    error = model.gradient_check(X, y)
    assert np.isfinite(error) and error < 1e-6
    print("Backpropagation gradient check: PASS")

    before = model.loss_and_gradients(X, y)[0]
    model.train_step(X, y)
    after = model.loss_and_gradients(X, y)[0]

    assert after < before
    assert np.allclose(model.predict_proba(X).sum(axis=1), 1)

    print(f"Loss before: {before:.6f}")
    print(f"Loss after:  {after:.6f}")
    print("One learning step: PASS")
    print("Full ANN training has not run yet.")