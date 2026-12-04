from __future__ import annotations

import re
from pathlib import Path

import pytest

from cpefit.fit import train_and_calibrate
from cpefit.mapper import Mapper

DATA = Path(__file__).resolve().parents[1] / "data"
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean(text: str) -> str:
    """Strip ANSI codes and collapse whitespace so CLI assertions survive any terminal."""
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA


@pytest.fixture(scope="session")
def fitted() -> tuple[Mapper, object]:
    return train_and_calibrate(DATA)


@pytest.fixture(scope="session")
def mapper(fitted) -> Mapper:
    return fitted[0]


@pytest.fixture(scope="session")
def report(fitted):
    return fitted[1]
