import logging

from detectron2.utils.logger import log_every_n, log_every_n_seconds, log_first_n


class Collect(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.seen = []

    def emit(self, record):
        self.seen.append([record.name, record.levelname, record.getMessage()])


def collector(name):
    handler = Collect()
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    return handler


def scenario_log_first_n_default_n_same_site_five_calls():
    handler = collector("nzsc.first.default")
    for i in range(5):
        log_first_n(logging.INFO, "call %d" % i, name="nzsc.first.default")
    return handler.seen


def scenario_log_first_n_n_two_same_site_five_calls():
    handler = collector("nzsc.first.two")
    for i in range(5):
        log_first_n(logging.WARNING, "call %d" % i, n=2, name="nzsc.first.two")
    return handler.seen


def scenario_log_first_n_n_zero():
    handler = collector("nzsc.first.zero")
    for i in range(3):
        log_first_n(logging.ERROR, "call %d" % i, n=0, name="nzsc.first.zero")
    return handler.seen


def scenario_log_first_n_message_key_repeated_and_new_messages():
    handler = collector("nzsc.first.message")
    for text in ["nzsc m1", "nzsc m2", "nzsc m1", "nzsc m3", "nzsc m2"]:
        log_first_n(logging.INFO, text, name="nzsc.first.message", key="message")
    log_first_n(logging.INFO, "nzsc m1", name="nzsc.first.message", key="message")
    return handler.seen


def scenario_log_first_n_message_key_n_two():
    handler = collector("nzsc.first.message2")
    for text in ["nzsc k1", "nzsc k1", "nzsc k1", "nzsc k2"]:
        log_first_n(logging.INFO, text, n=2, name="nzsc.first.message2", key="message")
    return handler.seen


def scenario_log_first_n_caller_and_message_key():
    handler = collector("nzsc.first.both")
    for text in ["nzsc b1", "nzsc b2", "nzsc b1", "nzsc b2"]:
        log_first_n(logging.INFO, text, name="nzsc.first.both", key=("caller", "message"))
    log_first_n(logging.INFO, "nzsc b1", name="nzsc.first.both", key=("caller", "message"))
    return handler.seen


def scenario_log_first_n_empty_tuple_key():
    log_first_n(logging.INFO, "nzsc empty key", name="nzsc.first.empty", key=())


def scenario_log_first_n_logger_name_given_and_level_debug():
    handler = collector("nzsc.first.debug")
    log_first_n(logging.DEBUG, "nzsc at debug", name="nzsc.first.debug")
    return handler.seen


def scenario_log_every_n_default_n_logs_all():
    handler = collector("nzsc.every.one")
    for i in range(1, 5):
        log_every_n(logging.INFO, "call %d" % i, name="nzsc.every.one")
    return handler.seen


def scenario_log_every_n_n_four_ten_calls():
    handler = collector("nzsc.every.four")
    for i in range(1, 11):
        log_every_n(logging.INFO, "call %d" % i, n=4, name="nzsc.every.four")
    return handler.seen


def scenario_log_every_n_n_two_two_sites():
    handler = collector("nzsc.every.sites")
    for i in range(1, 5):
        log_every_n(logging.INFO, "site a %d" % i, n=2, name="nzsc.every.sites")
        log_every_n(logging.WARNING, "site b %d" % i, n=3, name="nzsc.every.sites")
    return handler.seen


def scenario_log_every_n_seconds_long_interval_four_calls():
    handler = collector("nzsc.secs.long")
    for i in range(4):
        log_every_n_seconds(logging.INFO, "call %d" % i, n=100000, name="nzsc.secs.long")
    return handler.seen


def scenario_log_every_n_seconds_zero_interval_three_calls():
    handler = collector("nzsc.secs.zero")
    for i in range(3):
        log_every_n_seconds(logging.INFO, "call %d" % i, n=0, name="nzsc.secs.zero")
    return handler.seen


def scenario_log_every_n_seconds_negative_interval_three_calls():
    handler = collector("nzsc.secs.negative")
    for i in range(3):
        log_every_n_seconds(logging.WARNING, "call %d" % i, n=-5, name="nzsc.secs.negative")
    return handler.seen


def scenario_log_every_n_seconds_two_sites_long_interval():
    handler = collector("nzsc.secs.sites")
    for i in range(3):
        log_every_n_seconds(logging.INFO, "site a %d" % i, n=100000, name="nzsc.secs.sites")
        log_every_n_seconds(logging.INFO, "site b %d" % i, n=100000, name="nzsc.secs.sites")
    return handler.seen
