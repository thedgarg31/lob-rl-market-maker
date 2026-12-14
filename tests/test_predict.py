import numpy as np

from lobrl.predict import DataConfig, generate_day


def test_dataset_shapes_and_labels():
    cfg = DataConfig(steps_per_day=200, horizon=10)
    X, y = generate_day(123, cfg)
    assert X.shape[0] == y.shape[0] == 200 - 20 - 10
    assert set(np.unique(y)) <= {0, 1, 2}
    assert np.isfinite(X).all()


def test_features_use_only_the_past():
    # Two sessions with the same seed must produce the same rows up to any
    # point, regardless of how long they run afterwards.
    short = generate_day(7, DataConfig(steps_per_day=150))[0]
    long = generate_day(7, DataConfig(steps_per_day=300))[0]
    assert np.allclose(short, long[: len(short)])
