import logging
import pprint
import sys
from collections.abc import Mapping

import numpy as np


def print_csv_format(results):
    """Metrics with "-" in the name (the per-category ones) are left out."""
    assert isinstance(results, Mapping) or not len(results), results
    logger = logging.getLogger(__name__)
    for task, res in results.items():
        if isinstance(res, Mapping):
            main = {k: v for k, v in res.items() if "-" not in k}
            logger.info("copypaste: Task: {}".format(task))
            logger.info("copypaste: " + ",".join(main))
            logger.info("copypaste: " + ",".join("{0:.4f}".format(v) for v in main.values()))
        else:
            logger.info(f"copypaste: {task}={res}")


def verify_results(cfg, results):
    """Exits with status 1 unless results match cfg.TEST.EXPECTED_RESULTS within tolerance."""
    expected_results = cfg.TEST.EXPECTED_RESULTS
    if not len(expected_results):
        return True

    ok = True
    for task, metric, expected, tolerance in expected_results:
        actual = results[task].get(metric)
        if actual is None or not np.isfinite(actual) or abs(actual - expected) > tolerance:
            ok = False

    logger = logging.getLogger(__name__)
    if not ok:
        logger.error("Result verification failed!")
        logger.error("Expected Results: " + str(expected_results))
        logger.error("Actual Results: " + pprint.pformat(results))
        sys.exit(1)
    logger.info("Results verification passed.")
    return ok


def flatten_results_dict(results):
    """{k1: {k2: v}} -> {"k1/k2": v}, to any depth."""
    flat = {}
    for k, v in results.items():
        if isinstance(v, Mapping):
            for kk, vv in flatten_results_dict(v).items():
                flat[k + "/" + kk] = vv
        else:
            flat[k] = v
    return flat
