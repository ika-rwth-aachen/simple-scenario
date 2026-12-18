import subprocess
import sys

IMPORT_AND_LOG = """
import simple_scenario
logger.info("info")
logger.warning("warning")
"""


def run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", f"import sys\nfrom loguru import logger\n{code}"],
        capture_output=True,
        text=True,
        check=True,
    )


def test_only_warnings_by_default():
    result = run(IMPORT_AND_LOG)
    assert "warning" in result.stdout
    assert "info" not in result.stdout + result.stderr


def test_handlers_of_the_application_are_kept():
    setup = "logger.remove()\nlogger.add(sys.stderr, format='app: {message}')"
    result = run(setup + IMPORT_AND_LOG)
    assert result.stdout == ""
    assert result.stderr.splitlines() == ["app: info", "app: warning"]
