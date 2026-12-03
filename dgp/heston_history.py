"""Run the Heston calibration experiment."""

import numpy as np

from dgp.calibration import fit_calibration, summarize
from sec53_theoretical.market import sample_paths


# Buehler et al. use Heston in Deep Hedging (Sections 5.1-5.2).
# Fan's simulator gives us reference returns at a fixed starting variance.
rng = np.random.default_rng(42)
# Simulate 10,000 days to train the one-day forecast model.
history = sample_paths(n=1, rng=rng, parameters={"steps": 10000})

print("Stock price shape:", history["spot"].shape)
print("Variance shape:", history["variance"].shape)

# Check the first five prices.
spot = history["spot"][0]
print(spot[:5])
first_day_return = np.log(spot[1] / spot[0])
print(f"First-day log return: {first_day_return:.6f}")


daily_log_returns = np.log(spot[1:] / spot[:-1])
print("Number of daily log returns:", len(daily_log_returns))
print("First five daily log returns:", daily_log_returns[:5])

train_end = int(len(daily_log_returns) * 0.70)
val_end = int(len(daily_log_returns) * 0.85)

train_returns = daily_log_returns[:train_end]
val_returns = daily_log_returns[train_end:val_end]
test_returns = daily_log_returns[val_end:]

print("Train:", len(train_returns))
print("Validation:", len(val_returns))
print("Test:", len(test_returns))


# Use today's variance to predict the next day.
variance = history["variance"][0]

X = variance[:-1].reshape(-1, 1)
y = np.column_stack((daily_log_returns, variance[1:]))

X_train, y_train = X[:train_end], y[:train_end]
X_val, y_val = X[train_end:val_end], y[train_end:val_end]
X_test, y_test = X[val_end:], y[val_end:]

print("Training X and y shapes:", X_train.shape, y_train.shape)
print("First input:", X_train[0])
print("First target:", y_train[0])

# Scale the data using the training set.
variance_offset = 1e-12
X_model = np.log(X + variance_offset)
y_model = np.column_stack((y[:, 0], np.log(y[:, 1] + variance_offset)))

x_mean = X_model[:train_end].mean(axis=0)
x_std = X_model[:train_end].std(axis=0)
y_mean = y_model[:train_end].mean(axis=0)
y_std = y_model[:train_end].std(axis=0)

X_scaled = (X_model - x_mean) / x_std
y_scaled = (y_model - y_mean) / y_std

print("Training input std:", X_scaled[:train_end].std(axis=0).round(4))
print("Training target std:", y_scaled[:train_end].std(axis=0).round(4))

# Train the model for returns and variance.
import tensorflow as tf

tf.keras.utils.set_random_seed(42)


def gaussian_parameters(output):
    means = output[:, :2]
    scales = tf.nn.softplus(output[:, 2:4]) + 1e-3
    rho = 0.99 * tf.tanh(output[:, 4])
    return means, scales, rho


def gaussian_nll(y_true, output):
    means, scales, rho = gaussian_parameters(output)
    z = (tf.cast(y_true, output.dtype) - means) / scales
    remaining = 1.0 - tf.square(rho)
    squared_distance = (
        tf.square(z[:, 0])
        + tf.square(z[:, 1] - rho * z[:, 0]) / remaining
    )
    log_scale = tf.reduce_sum(tf.math.log(scales), axis=1)
    return (
        0.5 * squared_distance
        + log_scale
        + 0.5 * tf.math.log(remaining)
        + np.log(2.0 * np.pi)
    )


model = tf.keras.Sequential([
    tf.keras.Input(shape=(1,)),
    tf.keras.layers.Dense(32, activation="tanh"),
    tf.keras.layers.Dense(32, activation="tanh"),
    tf.keras.layers.Dense(5),
])
model.compile(optimizer="adam", loss=gaussian_nll)

training_log = model.fit(
    X_scaled[:train_end], y_scaled[:train_end],
    validation_data=(X_scaled[train_end:val_end], y_scaled[train_end:val_end]),
    epochs=20,
    batch_size=128,
    callbacks=[tf.keras.callbacks.EarlyStopping(
        patience=5, restore_best_weights=True
    )],
    verbose=2,
)

print(f"Best validation loss: {min(training_log.history['val_loss']):.4f}")


# Compare returns at the same starting variance.
def sample_nn_returns(start_variances, n_paths, draw_rng):
    raw_input = np.asarray(start_variances, dtype=float).reshape(-1, 1)
    scaled_input = (np.log(raw_input + variance_offset) - x_mean) / x_std
    means, scales, _ = gaussian_parameters(model(scaled_input, training=False))
    scaled_returns = draw_rng.normal(
        means.numpy()[:, :1], scales.numpy()[:, :1], size=(len(raw_input), n_paths)
    )
    return scaled_returns * y_std[0] + y_mean[0]


def sample_heston_returns(start_variances, n_paths, draw_rng):
    rows = []
    for start_variance in start_variances:
        prices = sample_paths(
            n=n_paths,
            rng=draw_rng,
            parameters={"s0": 100.0, "v0": start_variance, "steps": 1},
        )["spot"]
        rows.append(np.log(prices[:, 1] / prices[:, 0]))
    return np.array(rows)


n_paths = 1000
nn_preview = sample_nn_returns([0.04], n_paths, np.random.default_rng(202))[0]
heston_preview = sample_heston_returns([0.04], n_paths, np.random.default_rng(203))[0]
print("Same-start draws:", nn_preview.size, heston_preview.size)
print(f"Neural model 5% quantile: {np.quantile(nn_preview, 0.05):.4%}")
print(f"Heston 5% quantile: {np.quantile(heston_preview, 0.05):.4%}")

development_variances = np.array([0.004, 0.010, 0.020, 0.030, 0.045, 0.060, 0.090, 0.130])
test_variances = np.array([0.006, 0.015, 0.025, 0.035, 0.050, 0.070, 0.105, 0.150])

development_forecast = sample_nn_returns(
    development_variances, n_paths, np.random.default_rng(301)
)
development_reference = sample_heston_returns(
    development_variances, n_paths, np.random.default_rng(302)
)
calibration = fit_calibration(
    development_forecast, development_reference, development_variances, cutoff=0.04
)

test_forecast = sample_nn_returns(test_variances, n_paths, np.random.default_rng(401))
test_reference = sample_heston_returns(test_variances, n_paths, np.random.default_rng(402))
print("One-day Heston calibration:", calibration)
print("Group      Method          States  Pinball    Breaches")
for row in summarize(test_forecast, test_reference, test_variances, calibration):
    print(
        f"{row['group']:10} {row['method']:15} {row['origins']:>6}  "
        f"{row['pinball']:.6f}   {row['breaches']}/{row['outcomes']}"
    )
