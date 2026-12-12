import os
import time
from collections.abc import Generator
from pathlib import Path

import pytest

DEFAULT_TEST_BUDGET_SECONDS = 4.0
INTEGRATION_DIR = Path(__file__).resolve().parent / "integration"


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register custom pytest command-line options for test budgets."""
    parser.addoption(
        "--enforce-test-budget",
        action="store_true",
        default=False,
        help="Fail any test exceeding TEST_BUDGET_SECONDS.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register the integration marker for tests under tests/integration/."""
    config.addinivalue_line(
        "markers",
        "integration: auto-applied to tests under tests/integration/",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Automatically apply the integration marker to integration tests."""
    for item in items:
        item_path = Path(str(item.fspath)).resolve()
        if INTEGRATION_DIR in item_path.parents:
            item.add_marker(pytest.mark.integration)


@pytest.fixture(autouse=True)
def _enforce_per_test_budget(
    request: pytest.FixtureRequest,
) -> Generator[None, None, None]:
    enforce = bool(request.config.getoption("--enforce-test-budget"))
    limit = float(os.getenv("TEST_BUDGET_SECONDS", str(DEFAULT_TEST_BUDGET_SECONDS)))
    start = time.monotonic()
    yield
    elapsed = time.monotonic() - start
    if enforce and elapsed > limit:
        pytest.fail(
            f"Test {request.node.nodeid} exceeded budget "
            f"({elapsed:.2f}s > {limit:.2f}s)."
        )
