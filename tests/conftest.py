import pytest

# Reference parameters used throughout the suite.
S, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2


@pytest.fixture
def base():
    return dict(S=S, K=K, T=T, r=R, sigma=SIGMA)
