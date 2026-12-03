"""Edges of DatasetCatalog, Metadata and MetadataCatalog: one input for each function."""

from detectron2.data import DatasetCatalog, Metadata, MetadataCatalog

ALPHA = "nzc_scenario_alpha"
BETA = "nzc_scenario_beta"


def records():
    return [{"file_name": "a.jpg", "image_id": 1}]


def forget_datasets():
    for name in (ALPHA, BETA, ""):
        if name in DatasetCatalog:
            DatasetCatalog.pop(name)


def forget_metadata():
    for name in (ALPHA, BETA):
        if name in MetadataCatalog:
            MetadataCatalog.pop(name)


# DatasetCatalog


def scenario_dataset_get_of_a_name_that_was_never_registered():
    return DatasetCatalog.get(ALPHA)


def scenario_dataset_register_none_as_the_function():
    try:
        return DatasetCatalog.register(ALPHA, None)
    finally:
        forget_datasets()


def scenario_dataset_register_a_list_of_records_as_the_function():
    try:
        return DatasetCatalog.register(ALPHA, records())
    finally:
        forget_datasets()


def scenario_dataset_register_the_same_name_twice():
    try:
        DatasetCatalog.register(ALPHA, records)
        return DatasetCatalog.register(ALPHA, records)
    finally:
        forget_datasets()


def scenario_dataset_register_under_an_empty_name():
    try:
        DatasetCatalog.register("", records)
        return [DatasetCatalog.get(""), DatasetCatalog.list()[-1], str(DatasetCatalog)[-12:]]
    finally:
        forget_datasets()


def scenario_dataset_register_a_class_as_the_function():
    try:
        DatasetCatalog.register(ALPHA, dict)
        return DatasetCatalog.get(ALPHA)
    finally:
        forget_datasets()


def scenario_dataset_function_that_returns_nothing():
    try:
        DatasetCatalog.register(ALPHA, lambda: None)
        return DatasetCatalog.get(ALPHA)
    finally:
        forget_datasets()


def scenario_dataset_function_that_raises_a_key_error():
    def failing():
        raise KeyError("inside the dataset function")

    try:
        DatasetCatalog.register(ALPHA, failing)
        return DatasetCatalog.get(ALPHA)
    finally:
        forget_datasets()


def scenario_dataset_get_three_times_counts_three_calls():
    calls = []

    def counting():
        calls.append(len(calls))
        return list(calls)

    try:
        DatasetCatalog.register(ALPHA, counting)
        return [DatasetCatalog.get(ALPHA), DatasetCatalog.get(ALPHA), DatasetCatalog.get(ALPHA)]
    finally:
        forget_datasets()


def scenario_dataset_remove_of_a_name_that_was_never_registered():
    return DatasetCatalog.remove(ALPHA)


def scenario_dataset_remove_called_twice():
    try:
        DatasetCatalog.register(ALPHA, records)
        first = DatasetCatalog.remove(ALPHA)
        print("first remove returned", first)
        return DatasetCatalog.remove(ALPHA)
    finally:
        forget_datasets()


def scenario_dataset_get_after_remove():
    try:
        DatasetCatalog.register(ALPHA, records)
        DatasetCatalog.register(BETA, records)
        DatasetCatalog.remove(ALPHA)
        return DatasetCatalog.get(ALPHA)
    finally:
        forget_datasets()


def scenario_dataset_register_remove_register_moves_the_name_last():
    try:
        DatasetCatalog.register(ALPHA, records)
        DatasetCatalog.register(BETA, records)
        DatasetCatalog.remove(ALPHA)
        DatasetCatalog.register(ALPHA, records)
        return DatasetCatalog.list()[-2:]
    finally:
        forget_datasets()


def scenario_dataset_str_with_two_more_names():
    try:
        DatasetCatalog.register(ALPHA, records)
        DatasetCatalog.register(BETA, records)
        return [str(DatasetCatalog), repr(DatasetCatalog)]
    finally:
        forget_datasets()


def scenario_dataset_names_listed_before_any_registration():
    return DatasetCatalog.list()


# Metadata


def scenario_metadata_without_arguments():
    meta = Metadata()
    return [repr(meta), meta.name, meta.as_dict(), meta.get("name"), meta.get("other")]


def scenario_metadata_repr_after_two_attributes_were_set():
    return repr(Metadata(name="toy").set(thing_classes=["cat"], ignore_label=255))


def scenario_metadata_missing_key_without_a_name():
    return Metadata().thing_classes


def scenario_metadata_missing_key_with_a_name_only():
    return Metadata(name="toy").thing_classes


def scenario_metadata_missing_key_with_one_attribute_and_no_name():
    return Metadata(ignore_label=255).thing_classes


def scenario_metadata_missing_key_with_a_name_and_two_attributes():
    return Metadata(name="toy", ignore_label=255, json_file="a.json").thing_classes


def scenario_metadata_name_assigned_to_metadata_without_a_name():
    meta = Metadata()
    meta.name = "toy"
    return meta.as_dict()


def scenario_metadata_default_name_assigned_to_metadata_without_a_name():
    meta = Metadata()
    meta.name = "N/A"
    return [meta.as_dict(), repr(meta)]


def scenario_metadata_name_changed():
    meta = Metadata(name="toy")
    meta.name = "other"
    return meta.as_dict()


def scenario_metadata_integer_reassigned_as_equal_float_and_bool():
    meta = Metadata(name="toy")
    meta.count = 1
    meta.count = 1.0
    meta.count = True
    return [repr(meta), meta.as_dict()]


def scenario_metadata_list_reassigned_as_tuple():
    meta = Metadata(name="toy")
    meta.thing_classes = ["cat", "dog"]
    meta.thing_classes = ("cat", "dog")
    return meta.as_dict()


def scenario_metadata_none_then_a_value():
    meta = Metadata(name="toy")
    meta.json_file = None
    meta.json_file = "a.json"
    return meta.as_dict()


def scenario_metadata_set_without_keywords():
    return repr(Metadata(name="toy").set())


def scenario_metadata_set_three_keywords_the_second_in_conflict():
    meta = Metadata(name="toy", second=5)
    try:
        meta.set(first=1, second=2, third=3)
    except AssertionError as error:
        return [str(error), meta.as_dict()]
    return meta.as_dict()


def scenario_metadata_set_the_same_keywords_twice():
    meta = Metadata(name="toy")
    meta.set(first=1, second=[2]).set(first=1, second=[2])
    return [repr(meta), meta.get("first"), meta.get("second")]


def scenario_metadata_get_of_missing_keys_with_and_without_default():
    meta = Metadata(name="toy", zero=0)
    return [
        meta.get("missing"),
        meta.get("missing", 0),
        meta.get("missing", default=[]),
        meta.get("zero", 5),
        meta.get("name", "fallback"),
    ]


def scenario_metadata_equal_and_unequal_metadata():
    return [
        Metadata() == Metadata(),
        Metadata(name="toy") == Metadata(name="toy"),
        Metadata(name="toy") == Metadata(name="other"),
        Metadata(name="toy", ignore_label=0) == Metadata(name="toy").set(ignore_label=0),
    ]


def scenario_metadata_as_dict_changed_after_it_was_taken():
    meta = Metadata(name="toy", ignore_label=0)
    taken = meta.as_dict()
    taken["ignore_label"] = 255
    taken["extra"] = True
    return [meta.as_dict(), taken, meta.get("extra")]


# MetadataCatalog


def scenario_metadata_catalog_get_of_an_empty_name():
    return MetadataCatalog.get("")


def scenario_metadata_catalog_get_of_a_new_name():
    try:
        meta = MetadataCatalog.get(ALPHA)
        return [repr(meta), meta.as_dict(), MetadataCatalog.list()[-1]]
    finally:
        forget_metadata()


def scenario_metadata_catalog_get_twice_then_list():
    try:
        MetadataCatalog.get(ALPHA).set(ignore_label=0)
        MetadataCatalog.get(BETA)
        again = MetadataCatalog.get(ALPHA)
        return [repr(again), MetadataCatalog.list()[-2:]]
    finally:
        forget_metadata()


def scenario_metadata_catalog_conflicting_values_through_two_gets():
    try:
        MetadataCatalog.get(ALPHA).set(evaluator_type="coco")
        return MetadataCatalog.get(ALPHA).set(evaluator_type="lvis")
    finally:
        forget_metadata()


def scenario_metadata_catalog_missing_key_of_new_metadata():
    try:
        return MetadataCatalog.get(ALPHA).thing_classes
    finally:
        forget_metadata()


def scenario_metadata_catalog_missing_key_after_two_were_set():
    try:
        MetadataCatalog.get(ALPHA).set(ignore_label=0, json_file="a.json")
        return MetadataCatalog.get(ALPHA).thing_classes
    finally:
        forget_metadata()


def scenario_metadata_catalog_remove_of_an_unknown_name():
    return MetadataCatalog.remove(ALPHA)


def scenario_metadata_catalog_remove_called_twice():
    try:
        MetadataCatalog.get(ALPHA)
        first = MetadataCatalog.remove(ALPHA)
        print("first remove returned", first)
        return MetadataCatalog.remove(ALPHA)
    finally:
        forget_metadata()


def scenario_metadata_catalog_get_after_remove_starts_empty():
    try:
        removed = MetadataCatalog.get(ALPHA).set(evaluator_type="coco")
        MetadataCatalog.remove(ALPHA)
        fresh = MetadataCatalog.get(ALPHA).set(evaluator_type="lvis")
        return [repr(removed), repr(fresh), repr(MetadataCatalog.get(ALPHA))]
    finally:
        forget_metadata()


def scenario_metadata_catalog_str_with_two_more_names():
    try:
        MetadataCatalog.get(ALPHA)
        MetadataCatalog.get(BETA)
        return [str(MetadataCatalog), repr(MetadataCatalog)]
    finally:
        forget_metadata()


def scenario_metadata_catalog_names_listed_before_any_get():
    return MetadataCatalog.list()
