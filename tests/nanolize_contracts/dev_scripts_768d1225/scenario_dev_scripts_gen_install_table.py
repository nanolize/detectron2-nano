"""Scenarios of the program dev/packaging/gen_install_table.py: each runs one command line."""

import os
import runpy
import sys

PROGRAM_PARTS = ("dev", "packaging", "gen_install_table.py")


def program_path():
    here = os.path.dirname(os.path.abspath(__file__))
    roots = [os.path.abspath(os.path.join(here, *([os.pardir] * up))) for up in (3, 2, 1, 0)]
    roots.append(os.getcwd())
    for root in roots:
        candidate = os.path.join(root, *PROGRAM_PARTS)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(os.path.join(*PROGRAM_PARTS))


def run_program(*args):
    """Run the program with the given command line; return its exit code, None without one."""
    path = program_path()
    saved = sys.argv
    sys.argv = ["gen_install_table.py"] + list(args)
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as e:
        return "exit {!r}".format(e.code)
    finally:
        sys.argv = saved
    return None


def scenario_no_arguments():
    return run_program()


def scenario_d2_version_0_6():
    return run_program("--d2-version", "0.6")


def scenario_d2_version_joined_with_equals_sign():
    return run_program("--d2-version=0.5")


def scenario_d2_version_empty_string():
    return run_program("--d2-version", "")


def scenario_d2_version_zero():
    return run_program("--d2-version", "0")


def scenario_d2_version_with_local_label_and_spaces():
    return run_program("--d2-version", " 0.6+cu111 rc 1 ")


def scenario_d2_version_containing_braces():
    return run_program("--d2-version", "{cuda}{0}")


def scenario_d2_version_given_twice():
    return run_program("--d2-version", "0.5", "--d2-version", "0.6")


def scenario_option_abbreviated_to_d2():
    return run_program("--d2", "0.6")


def scenario_d2_version_without_value_then_no_arguments():
    return [run_program("--d2-version"), run_program()]


def scenario_unknown_option_then_no_arguments():
    return [run_program("--torch-version", "1.10"), run_program()]


def scenario_positional_argument_then_no_arguments():
    return [run_program("0.6"), run_program()]


def scenario_d2_version_0_6_then_no_arguments_then_0_6_again():
    return [run_program("--d2-version", "0.6"), run_program(), run_program("--d2-version", "0.6")]
