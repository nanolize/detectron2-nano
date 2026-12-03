import logging


def verbosity_to_level(verbosity) -> int:
    if verbosity is not None:
        if verbosity == 1:
            return logging.INFO
        if verbosity >= 2:
            return logging.DEBUG
    return logging.WARNING
