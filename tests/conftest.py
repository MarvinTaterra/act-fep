"""Pytest configuration: marker registration only."""


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: end-to-end sampling that takes several seconds")
    config.addinivalue_line("markers", "integration: needs external tools such as AmberTools")
    config.addinivalue_line("markers", "gpu: needs a GPU platform")
