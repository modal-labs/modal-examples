import pathlib

import pytest


def pytest_ignore_collect(collection_path: pathlib.Path, config: pytest.Config) -> bool:
    if collection_path.suffix != ".py":
        return False
    with open(collection_path) as file:
        if file.readline() != "# ---\n":
            return False
        for line in file:
            if line == "# ---\n":
                return False
            if line.rstrip("\n") == "# pytest: false":
                return True
    return False
