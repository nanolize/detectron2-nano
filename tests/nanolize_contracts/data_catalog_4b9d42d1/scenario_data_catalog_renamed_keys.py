"""Metadata keys that were renamed: what an old key reads and stores, and what is logged.

Only the first function reads an old key more than once: the warning is logged a limited
number of times in one process, and that function shows the limit.
"""

import logging

from detectron2.data import Metadata


class Collector(logging.Handler):
    """Keeps the level and the text of every record that reaches the project's logger."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.seen = []

    def emit(self, record):
        self.seen.append([record.levelname, record.getMessage()])


def logged_while(action):
    collector = Collector()
    logger = logging.getLogger("detectron2")
    logger.addHandler(collector)
    try:
        result = action()
    finally:
        logger.removeHandler(collector)
    return [result, collector.seen]


def scenario_old_key_class_names_read_twelve_times():
    meta = Metadata(name="toy", thing_classes=["cat", "dog"])

    def action():
        return [meta.class_names for _ in range(12)][-1]

    return logged_while(action)


def scenario_old_key_stuff_class_names_assigned():
    meta = Metadata(name="toy")

    def action():
        meta.set(stuff_class_names=["sky"])
        return meta.as_dict()

    result, seen = logged_while(action)
    return [result, sorted(set(text for level, text in seen))]


def scenario_old_key_dataset_id_to_contiguous_id_assigned_in_conflict():
    meta = Metadata(name="toy", thing_dataset_id_to_contiguous_id={1: 0})

    def action():
        try:
            meta.set(dataset_id_to_contiguous_id={2: 0})
        except AssertionError as error:
            return [str(error), meta.as_dict()]
        return meta.as_dict()

    result, seen = logged_while(action)
    return [result, sorted(set(text for level, text in seen))]


def scenario_old_key_read_before_the_new_key_was_set():
    meta = Metadata(name="toy", ignore_label=0)

    def action():
        try:
            return meta.class_names
        except AttributeError as error:
            return str(error)

    return logged_while(action)[0]


def scenario_old_key_asked_with_get_and_a_default():
    meta = Metadata(name="toy", stuff_classes=["sky"])

    def action():
        return [meta.get("stuff_class_names", "fallback"), meta.get("class_names", "fallback")]

    return logged_while(action)[0]
