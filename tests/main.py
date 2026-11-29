import unittest
from datetime import datetime
from tests.model import TestPendubotModel
from tests.controllers import TestControllers
from path import Path

available_tests = {
    "pre_run": TestPendubotModel,
    "controllers": TestControllers,
}

def _log(result, log_file: str = "test_results.log"):
    """Log a message to the specified log file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    s = 50
    breaker = "=" * s
    test_dir = Path(__file__).parent
    log_file = test_dir / log_file  
    with open(log_file, "a") as f:
        header = f'=== Test run at: {timestamp} '
        f.write(f"{breaker}\n{header}{'='*(s - len(header))}\n{breaker}\n")
        f.write(f"Ran {result.testsRun} tests\n")
        f.write(f"Failures: {len(result.failures)}\n")
        f.write(f"Errors: {len(result.errors)}\n")
        if result.failures or result.errors:
            f.write("\nDetailed results:\n")
            for test, traceback in result.failures + result.errors:
                f.write(f"{test}: {traceback}\n")

def run_tests(target: str = "pre_run"):
    for t in target if isinstance(target, list) else [target]:
        if t not in available_tests:
            raise ValueError(f"Invalid target: {t}. Available targets: {list(available_tests)}")

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(available_tests[t])
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        _log(result)

