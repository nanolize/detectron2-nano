"""Tests of the program dev/packaging/gen_install_table.py, run as a user runs it."""

import os
import re
import runpy
import sys
from html.parser import HTMLParser

PROGRAM_PARTS = ("dev", "packaging", "gen_install_table.py")

# What the table offers: every CUDA row, top to bottom, with the torch versions it has wheels for.
TORCH_COLUMNS = ["1.10", "1.9", "1.8"]
CUDA_ROWS = [
    ("11.3", "cu113", ["1.10"]),
    ("11.1", "cu111", ["1.10", "1.9", "1.8"]),
    ("10.2", "cu102", ["1.10", "1.9", "1.8"]),
    ("10.1", "cu101", ["1.8"]),
    ("cpu", "cpu", ["1.10", "1.9", "1.8"]),
]
WHEELS = "https://dl.fbaipublicfiles.com/detectron2/wheels"


def program_path():
    here = os.path.dirname(os.path.abspath(__file__))
    roots = [os.path.abspath(os.path.join(here, *([os.pardir] * up))) for up in (3, 2, 1, 0)]
    roots.append(os.getcwd())
    for root in roots:
        candidate = os.path.join(root, *PROGRAM_PARTS)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(os.path.join(*PROGRAM_PARTS))


def run_program(capsys, *args):
    """Run the program with the given command line; return (exit code, stdout, stderr)."""
    path = program_path()
    saved = sys.argv
    sys.argv = ["gen_install_table.py"] + list(args)
    code = None
    try:
        try:
            runpy.run_path(path, run_name="__main__")
        except SystemExit as e:
            code = 0 if e.code is None else e.code
    finally:
        sys.argv = saved
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def expected_cell(requirement, suffix, torch):
    return (
        "<details><summary> install </summary><pre><code>"
        "python -m pip install {} -f \\\n"
        "  {}/{}/torch{}/index.html\n"
        "</code></pre> </details>"
    ).format(requirement, WHEELS, suffix, torch)


def expected_table(requirement):
    out = '<table class="docutils"><tbody><th width="80"> CUDA </th>'
    for torch in TORCH_COLUMNS:
        out += '<th valign="bottom" align="left" width="100">torch {}</th>'.format(torch)
    for cuda, suffix, available in CUDA_ROWS:
        out += ' <tr><td align="left">{}</td>'.format(cuda)
        for torch in TORCH_COLUMNS:
            cell = expected_cell(requirement, suffix, torch) if torch in available else ""
            out += '<td align="left">{} </td> '.format(cell)
        out += "</tr>"
    return out + "</tbody></table>\n"


class TableReader(HTMLParser):
    """Collects the text of the header cells and of the cells of every row."""

    def __init__(self):
        super().__init__()
        self.headers = []
        self.rows = []
        self.target = None

    def handle_starttag(self, tag, attrs):
        if tag == "th":
            self.headers.append("")
            self.target = "th"
        elif tag == "tr":
            self.rows.append([])
        elif tag == "td":
            self.rows[-1].append("")
            self.target = "td"

    def handle_endtag(self, tag):
        if tag in ("th", "td"):
            self.target = None

    def handle_data(self, data):
        if self.target == "th":
            self.headers[-1] += data
        elif self.target == "td":
            self.rows[-1][-1] += data


def read_table(html):
    reader = TableReader()
    reader.feed(html)
    reader.close()
    return reader.headers, reader.rows


def test_without_arguments_prints_unpinned_table(capsys):
    code, out, err = run_program(capsys)
    assert code is None
    assert err == ""
    assert out == expected_table("detectron2")
    assert "detectron2==" not in out


def test_without_arguments_output_shape(capsys):
    code, out, err = run_program(capsys)
    assert out.startswith('<table class="docutils"><tbody><th width="80"> CUDA </th>')
    assert out.endswith("</tr></tbody></table>\n")
    assert not out.endswith("\n\n")
    assert out.count("\n") == 23  # two inside each of the 11 install cells, one at the end
    assert out.count("<tr>") == 5
    assert out.count("</tr>") == 5
    assert out.count('<td align="left">') == 20
    assert out.count("<details>") == 11
    assert out.count("python -m pip install detectron2 -f \\\n  " + WHEELS + "/") == 11


def test_d2_version_pins_every_install_command(capsys):
    code, out, err = run_program(capsys, "--d2-version", "0.6")
    assert code is None
    assert err == ""
    assert out == expected_table("detectron2==0.6")
    assert out.count("python -m pip install detectron2==0.6 -f \\\n") == 11
    assert "install detectron2 -f" not in out


def test_d2_version_first_and_last_cells(capsys):
    code, out, err = run_program(capsys, "--d2-version", "0.6")
    first = (
        ' <tr><td align="left">11.3</td><td align="left"><details><summary> install </summary>'
        "<pre><code>python -m pip install detectron2==0.6 -f \\\n"
        "  https://dl.fbaipublicfiles.com/detectron2/wheels/cu113/torch1.10/index.html\n"
        '</code></pre> </details> </td> <td align="left"> </td> <td align="left"> </td> </tr>'
    )
    last = (
        "<pre><code>python -m pip install detectron2==0.6 -f \\\n"
        "  https://dl.fbaipublicfiles.com/detectron2/wheels/cpu/torch1.8/index.html\n"
        "</code></pre> </details> </td> </tr></tbody></table>\n"
    )
    assert first in out
    assert out.endswith(last)


def test_table_columns_and_rows_are_ordered_newest_first(capsys):
    code, out, err = run_program(capsys, "--d2-version", "0.6")
    headers, rows = read_table(out)
    assert headers == [" CUDA ", "torch 1.10", "torch 1.9", "torch 1.8"]
    assert [row[0] for row in rows] == ["11.3", "11.1", "10.2", "10.1", "cpu"]
    assert [len(row) for row in rows] == [4, 4, 4, 4, 4]


def test_table_cells_hold_matching_wheel_index_or_nothing(capsys):
    code, out, err = run_program(capsys, "--d2-version", "0.6")
    headers, rows = read_table(out)
    found = {}
    assert len(headers) == 4
    for row in rows:
        assert len(row) == len(headers)
        for header, cell in zip(headers[1:], row[1:]):
            links = re.findall(r"wheels/(\w+)/torch([\d.]+)/index\.html", cell)
            if links:
                assert len(links) == 1
                assert header == "torch " + links[0][1]
                assert cell.startswith(" install python -m pip install detectron2==0.6 -f \\\n")
                found.setdefault(row[0], []).append(links[0])
            else:
                assert cell == " "
    assert found == {
        "11.3": [("cu113", "1.10")],
        "11.1": [("cu111", "1.10"), ("cu111", "1.9"), ("cu111", "1.8")],
        "10.2": [("cu102", "1.10"), ("cu102", "1.9"), ("cu102", "1.8")],
        "10.1": [("cu101", "1.8")],
        "cpu": [("cpu", "1.10"), ("cpu", "1.9"), ("cpu", "1.8")],
    }


def test_d2_version_joined_with_equals_sign(capsys):
    code, out, err = run_program(capsys, "--d2-version=0.5")
    assert code is None
    assert out == expected_table("detectron2==0.5")


def test_d2_version_empty_string_is_like_no_version(capsys):
    code, out, err = run_program(capsys, "--d2-version", "")
    assert code is None
    assert err == ""
    assert out == expected_table("detectron2")
    assert "==" not in out


def test_d2_version_text_is_used_as_given(capsys):
    for version in ["0", "0.0", "1", "0.4.1", "0.6+cu111", "1.0rc1"]:
        code, out, err = run_program(capsys, "--d2-version", version)
        assert code is None
        assert out == expected_table("detectron2==" + version)
        assert out.count("detectron2==" + version + " -f ") == 11


def test_d2_version_given_twice_uses_the_last(capsys):
    code, out, err = run_program(capsys, "--d2-version", "0.5", "--d2-version", "0.6")
    assert code is None
    assert out == expected_table("detectron2==0.6")
    assert "0.5" not in out


def test_d2_version_without_value_is_rejected(capsys):
    code, out, err = run_program(capsys, "--d2-version")
    assert code == 2
    assert out == ""
    assert "--d2-version" in err
    assert "<table" not in err


def test_unknown_option_is_rejected(capsys):
    code, out, err = run_program(capsys, "--torch-version", "1.10")
    assert code == 2
    assert out == ""
    assert "--torch-version" in err


def test_positional_argument_is_rejected(capsys):
    code, out, err = run_program(capsys, "0.6")
    assert code == 2
    assert out == ""
    assert "0.6" in err


def test_help_lists_the_option_and_prints_no_table(capsys):
    code, out, err = run_program(capsys, "--help")
    assert code == 0
    assert "--d2-version" in out
    assert "<table" not in out
    assert err == ""


def test_runs_are_independent_of_each_other(capsys):
    pinned = run_program(capsys, "--d2-version", "0.6")
    plain = run_program(capsys)
    failed = run_program(capsys, "--d2-version")
    again = run_program(capsys, "--d2-version", "0.6")
    assert pinned == (None, expected_table("detectron2==0.6"), "")
    assert plain == (None, expected_table("detectron2"), "")
    assert failed[0] == 2
    assert failed[1] == ""
    assert again == pinned
