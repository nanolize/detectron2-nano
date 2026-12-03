#!/usr/bin/env python
# Prints the HTML table of install commands for the pre-built wheels.

import argparse

template = """<details><summary> install </summary><pre><code>\
python -m pip install detectron2{d2_version} -f \\
  https://dl.fbaipublicfiles.com/detectron2/wheels/{cuda}/torch{torch}/index.html
</code></pre> </details>"""
CUDA_SUFFIX = {
    "11.3": "cu113",
    "11.1": "cu111",
    "11.0": "cu110",
    "10.2": "cu102",
    "10.1": "cu101",
    "10.0": "cu100",
    "9.2": "cu92",
    "cpu": "cpu",
}
# torch version -> the CUDA versions it has wheels for
WHEELS = {
    "1.10": ["11.3", "11.1", "10.2", "cpu"],
    "1.9": ["11.1", "10.2", "cpu"],
    "1.8": ["11.1", "10.2", "10.1", "cpu"],
}


def gen_header(torch_versions):
    return '<table class="docutils"><tbody><th width="80"> CUDA </th>' + "".join(
        f'<th valign="bottom" align="left" width="100">torch {t}</th>' for t in torch_versions
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--d2-version", help="detectron2 version number, default to empty")
    args = parser.parse_args()
    d2_version = f"=={args.d2_version}" if args.d2_version else ""

    torch_versions = sorted(WHEELS, key=lambda x: int(x.split(".")[1]), reverse=True)
    cuda_versions = sorted(
        {cu for versions in WHEELS.values() for cu in versions},
        key=lambda x: float(x) if x != "cpu" else 0,
        reverse=True,
    )

    table = gen_header(torch_versions)
    for cu in cuda_versions:
        table += f' <tr><td align="left">{cu}</td>'
        for torch in torch_versions:
            cell = ""
            if cu in WHEELS[torch]:
                cell = template.format(d2_version=d2_version, cuda=CUDA_SUFFIX[cu], torch=torch)
            table += f'<td align="left">{cell} </td> '
        table += "</tr>"
    print(table + "</tbody></table>")
