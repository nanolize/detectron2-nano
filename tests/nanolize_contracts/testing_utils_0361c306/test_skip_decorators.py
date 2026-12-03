import os
import unittest
import pytest
import torch

from detectron2.utils.testing import (
    skipIfOnCPUCI,
    skipIfUnsupportedMinOpsetVersion,
    skipIfUnsupportedMinTorchVersion,
)

ON_CPU_CI_REASON = "The test is too slow on CPUs and will be executed on CircleCI's GPU jobs."


class WithOpset:
    """Stands for a test case that exports with one ONNX opset."""

    def __init__(self, opset_version: int) -> None:
        self.opset_version = opset_version


class WithoutOpset:
    pass


def run_case(case_class: type) -> unittest.TestResult:
    result = unittest.TestResult()
    unittest.defaultTestLoader.loadTestsFromTestCase(case_class).run(result)
    return result


def test_min_opset_runs_at_and_above_the_minimum() -> None:
    calls = []

    @skipIfUnsupportedMinOpsetVersion(11)
    def body(self):
        calls.append(self.opset_version)
        return "ran %d" % self.opset_version

    assert body(WithOpset(11)) == "ran 11"
    assert body(WithOpset(12)) == "ran 12"
    assert calls == [11, 12]


def test_min_opset_skips_below_the_minimum() -> None:
    calls = []

    @skipIfUnsupportedMinOpsetVersion(11)
    def body(self):
        calls.append(self.opset_version)

    with pytest.raises(unittest.SkipTest) as excinfo:
        body(WithOpset(10))
    assert str(excinfo.value) == "Unsupported opset_version 10, required is 11"
    # the decorated function was not called
    assert calls == []


def test_min_opset_uses_current_opset_version_without_attribute() -> None:
    @skipIfUnsupportedMinOpsetVersion(11, 9)
    def too_old(self):
        return "ran"

    @skipIfUnsupportedMinOpsetVersion(11, current_opset_version=11)
    def new_enough(self):
        return "ran"

    with pytest.raises(unittest.SkipTest) as excinfo:
        too_old(WithoutOpset())
    assert str(excinfo.value) == "Unsupported opset_version 9, required is 11"
    assert new_enough(WithoutOpset()) == "ran"


def test_min_opset_attribute_wins_over_current_opset_version() -> None:
    @skipIfUnsupportedMinOpsetVersion(11, 9)
    def body(self):
        return "ran"

    # the object's own opset_version is used, not the 9 given to the decorator
    assert body(WithOpset(12)) == "ran"

    @skipIfUnsupportedMinOpsetVersion(11, 16)
    def other(self):
        return "ran"

    with pytest.raises(unittest.SkipTest) as excinfo:
        other(WithOpset(7))
    assert str(excinfo.value) == "Unsupported opset_version 7, required is 11"


def test_min_opset_decorated_method_in_a_test_case() -> None:
    ran = []

    class Case(unittest.TestCase):
        opset_version = 9

        @skipIfUnsupportedMinOpsetVersion(11)
        def test_needs_11(self):
            ran.append("needs_11")

        @skipIfUnsupportedMinOpsetVersion(9)
        def test_needs_9(self):
            ran.append("needs_9")

    result = run_case(Case)
    assert result.testsRun == 2
    assert result.wasSuccessful()
    assert [reason for _, reason in result.skipped] == [
        "Unsupported opset_version 9, required is 11"
    ]
    assert ran == ["needs_9"]


def test_min_torch_version_runs_when_torch_is_new_enough() -> None:
    installed = torch.__version__.split("+")[0]
    for min_version in ["1.0.0", "1.10", installed]:

        @skipIfUnsupportedMinTorchVersion(min_version)
        def body():
            return "ran"

        assert body() == "ran"


def test_min_torch_version_skips_when_torch_is_too_old() -> None:
    calls = []

    @skipIfUnsupportedMinTorchVersion("99.0.0")
    def body():
        calls.append(1)

    with pytest.raises(unittest.SkipTest) as excinfo:
        body()
    expected = f"module 'torch' has __version__ {torch.__version__}, required is: 99.0.0"
    assert str(excinfo.value) == expected
    assert calls == []


def test_min_torch_version_on_a_test_case_class() -> None:
    ran = []

    @skipIfUnsupportedMinTorchVersion("99.0.0")
    class Skipped(unittest.TestCase):
        def test_one(self):
            ran.append("skipped case")

    @skipIfUnsupportedMinTorchVersion("1.0.0")
    class Kept(unittest.TestCase):
        def test_one(self):
            ran.append("kept case")

    result = run_case(Skipped)
    assert result.wasSuccessful()
    assert [reason for _, reason in result.skipped] == [
        f"module 'torch' has __version__ {torch.__version__}, required is: 99.0.0"
    ]
    result = run_case(Kept)
    assert result.testsRun == 1
    assert result.wasSuccessful()
    assert result.skipped == []
    assert ran == ["kept case"]


def test_skip_if_on_cpu_ci_follows_the_ci_environment() -> None:
    @skipIfOnCPUCI
    def body():
        return "ran"

    if os.environ.get("CI") and not torch.cuda.is_available():
        with pytest.raises(unittest.SkipTest) as excinfo:
            body()
        assert str(excinfo.value) == ON_CPU_CI_REASON
    else:
        assert body() == "ran"
