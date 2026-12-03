import os
import runpy
import sys


def find_densepose_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.getcwd()]
    while True:
        candidates.append(here)
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    for base in candidates:
        path = os.path.join(base, "projects", "DensePose")
        if os.path.isfile(os.path.join(path, "apply_net.py")):
            return path
    raise RuntimeError("projects/DensePose not found")


def run_program(name, args):
    """Run ``python <name> <args>`` at a width of 80 columns; return the exit code."""
    directory = find_densepose_dir()
    old_argv = sys.argv
    old_path = list(sys.path)
    old_columns = os.environ.get("COLUMNS")
    os.environ["COLUMNS"] = "80"
    sys.argv = [name] + list(args)
    sys.path.insert(0, directory)
    try:
        runpy.run_path(os.path.join(directory, name), run_name="__main__")
    except SystemExit as exc:
        return "exit %r" % (exc.code,)
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path
        if old_columns is None:
            os.environ.pop("COLUMNS", None)
        else:
            os.environ["COLUMNS"] = old_columns
    return "returned"


DATASET = "nanolize_densepose_tools_scenario_entries"


def query_entries(args):
    from detectron2.data import DatasetCatalog

    entries = [
        {"file_name": "images/%d.png" % number, "image_id": number, "split": split}
        for number, split in [(1, "train"), (2, "val"), (3, "train"), (4, "val")]
    ]
    DatasetCatalog.register(DATASET, lambda: entries)
    try:
        return run_program("query_db.py", args)
    finally:
        DatasetCatalog.remove(DATASET)


def scenario_apply_net_no_arguments():
    return run_program("apply_net.py", [])


def scenario_apply_net_dump_help():
    return run_program("apply_net.py", ["dump", "--help"])


def scenario_apply_net_show_help():
    return run_program("apply_net.py", ["show", "--help"])


def scenario_apply_net_dump_without_positionals():
    return run_program("apply_net.py", ["dump"])


def scenario_apply_net_show_without_visualizations():
    return run_program("apply_net.py", ["show", "cfg.yaml", "model.pkl", "in.png"])


def scenario_apply_net_show_min_score_not_a_number():
    return run_program("apply_net.py", ["show", "c.yaml", "m.pkl", "i.png", "bbox", "--min_score", "x"])


def scenario_apply_net_show_nms_thresh_not_a_number():
    return run_program("apply_net.py", ["show", "c.yaml", "m.pkl", "i.png", "bbox", "--nms_thresh", "x"])


def scenario_apply_net_unknown_action():
    return run_program("apply_net.py", ["frobnicate"])


def scenario_apply_net_dump_config_file_missing():
    return run_program("apply_net.py", ["dump", "no_such_config.yaml", "", "no_such_input"])


def scenario_query_db_no_arguments():
    return run_program("query_db.py", [])


def scenario_query_db_print_help():
    return run_program("query_db.py", ["print", "--help"])


def scenario_query_db_show_help():
    return run_program("query_db.py", ["show", "--help"])


def scenario_query_db_print_without_positionals():
    return run_program("query_db.py", ["print"])


def scenario_query_db_show_without_visualizations():
    return run_program("query_db.py", ["show", "some_dataset", "*"])


def scenario_query_db_max_entries_not_an_integer():
    return run_program("query_db.py", ["print", "some_dataset", "*", "--max-entries", "1.5"])


def scenario_query_db_print_all_entries():
    return query_entries(["print", DATASET, "*"])


def scenario_query_db_print_int_value():
    return query_entries(["print", DATASET, "image_id:int=3"])


def scenario_query_db_print_int_range():
    return query_entries(["print", DATASET, "image_id:int=2-3"])


def scenario_query_db_print_string_value():
    return query_entries(["print", DATASET, "split=train"])


def scenario_query_db_print_two_constraints():
    return query_entries(["print", DATASET, "split:str=val,image_id:int=1-2"])


def scenario_query_db_print_untyped_number_matches_nothing():
    return query_entries(["print", DATASET, "image_id=3"])


def scenario_query_db_print_max_entries_two():
    return query_entries(["print", DATASET, "*", "--max-entries", "2"])


def scenario_query_db_print_max_entries_zero():
    return query_entries(["print", DATASET, "*", "--max-entries", "0"])


def scenario_query_db_print_max_entries_before_selection():
    return query_entries(["print", DATASET, "image_id:int=4", "--max-entries", "3"])


def scenario_query_db_selector_without_equal_sign():
    return query_entries(["print", DATASET, "image_id"])


def scenario_query_db_selector_empty_field_name():
    return query_entries(["print", DATASET, "=3"])


def scenario_query_db_selector_empty_field_name_before_type():
    return query_entries(["print", DATASET, ":int=3"])


def scenario_query_db_selector_unknown_field():
    return query_entries(["print", DATASET, "height:int=3"])


def scenario_query_db_show_unknown_visualization():
    return query_entries(["show", DATASET, "*", "nope"])


def scenario_train_net_help():
    return run_program("train_net.py", ["--help"])


def scenario_train_net_num_gpus_not_an_integer():
    return run_program("train_net.py", ["--num-gpus", "x"])


def scenario_train_net_unknown_option():
    return run_program("train_net.py", ["--no-such-option"])


def scenario_train_net_without_config_file():
    return run_program("train_net.py", [])
