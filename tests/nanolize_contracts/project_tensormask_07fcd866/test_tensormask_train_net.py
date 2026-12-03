"""The program projects/TensorMask/train_net.py, run the way a user runs it."""
import pathlib
import runpy
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
if not (ROOT / "projects" / "TensorMask").is_dir():
    ROOT = pathlib.Path.cwd()
PROJECT = ROOT / "projects" / "TensorMask"
PROGRAM = PROJECT / "train_net.py"
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


def run_program(*args):
    saved = sys.argv
    sys.argv = [str(PROGRAM)] + [str(a) for a in args]
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = saved


def run_eval_only(config_name, output_dir):
    """Build the model of a shipped config on the CPU and evaluate it on no data set."""
    run_program(
        "--config-file", PROJECT / "configs" / config_name,
        "--eval-only",
        "MODEL.WEIGHTS", "",
        "MODEL.DEVICE", "cpu",
        "DATASETS.TEST", "()",
        "OUTPUT_DIR", output_dir,
    )
    with open(output_dir / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_help_lists_options_and_exits_zero(capsys):
    with pytest.raises(SystemExit) as info:
        run_program("--help")
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert "--config-file" in out
    assert "--eval-only" in out
    assert "--resume" in out
    assert "--num-gpus" in out


def test_unknown_option_exits_with_status_two(capsys):
    with pytest.raises(SystemExit) as info:
        run_program("--bogus-flag")
    assert info.value.code == 2
    assert "--bogus-flag" in capsys.readouterr().err


def test_eval_only_run_writes_the_tensormask_config(tmp_path, capsys):
    out_dir = tmp_path / "out"
    cfg = run_eval_only("tensormask_R_50_FPN_1x.yaml", out_dir)
    out = capsys.readouterr().out
    assert "Command Line Args: Namespace(" in out
    assert "eval_only=True" in out

    assert (out_dir / "log.txt").is_file()
    model = cfg["MODEL"]
    assert model["META_ARCHITECTURE"] == "TensorMask"
    assert model["MASK_ON"] is True
    assert model["DEVICE"] == "cpu"
    assert model["WEIGHTS"] == ""
    assert model["BACKBONE"]["NAME"] == "build_retinanet_resnet_fpn_backbone"
    assert model["RESNETS"]["DEPTH"] == 50
    assert model["RESNETS"]["OUT_FEATURES"] == ["res2", "res3", "res4", "res5"]
    assert model["FPN"]["IN_FEATURES"] == ["res2", "res3", "res4", "res5"]
    assert model["FPN"]["FUSE_TYPE"] == "avg"
    assert model["ANCHOR_GENERATOR"]["SIZES"] == [
        [44, 60], [88, 120], [176, 240], [352, 480], [704, 960], [1408, 1920]
    ]
    assert model["ANCHOR_GENERATOR"]["ASPECT_RATIOS"] == [[1.0]]
    # the options the project adds, with its defaults and what the config file sets
    assert model["TENSOR_MASK"] == {
        "ALIGNED_ON": True,
        "BBOX_CHANNELS": 128,
        "BBOX_REG_WEIGHTS": [1.5, 1.5, 0.75, 0.75],
        "BIPYRAMID_ON": True,
        "CLS_CHANNELS": 256,
        "FOCAL_LOSS_ALPHA": 0.3,
        "FOCAL_LOSS_GAMMA": 3.0,
        "IN_FEATURES": ["p2", "p3", "p4", "p5", "p6", "p7"],
        "MASK_CHANNELS": 128,
        "MASK_LOSS_WEIGHT": 2.0,
        "NMS_THRESH_TEST": 0.5,
        "NUM_CLASSES": 80,
        "NUM_CONVS": 4,
        "POSITIVE_WEIGHT": 1.5,
        "SCORE_THRESH_TEST": 0.05,
        "TOPK_CANDIDATES_TEST": 6000,
    }
    assert cfg["DATASETS"]["TRAIN"] == ["coco_2017_train"]
    assert cfg["DATASETS"]["TEST"] == []
    assert cfg["SOLVER"]["IMS_PER_BATCH"] == 16
    assert cfg["SOLVER"]["BASE_LR"] == 0.02
    assert cfg["SOLVER"]["STEPS"] == [60000, 80000]
    assert cfg["SOLVER"]["MAX_ITER"] == 90000
    assert cfg["OUTPUT_DIR"] == str(out_dir)
    assert cfg["VERSION"] == 2


def test_eval_only_run_of_the_6x_schedule(tmp_path):
    cfg = run_eval_only("tensormask_R_50_FPN_6x.yaml", tmp_path / "out6")
    assert cfg["MODEL"]["META_ARCHITECTURE"] == "TensorMask"
    assert cfg["MODEL"]["TENSOR_MASK"]["ALIGNED_ON"] is True
    assert cfg["MODEL"]["TENSOR_MASK"]["BIPYRAMID_ON"] is True
    assert cfg["SOLVER"]["STEPS"] == [480000, 520000]
    assert cfg["SOLVER"]["MAX_ITER"] == 540000
    assert cfg["INPUT"]["MIN_SIZE_TRAIN"] == [640, 800]
    assert cfg["INPUT"]["MIN_SIZE_TRAIN_SAMPLING"] == "range"


def test_command_line_overrides_a_tensormask_option(tmp_path):
    out_dir = tmp_path / "override"
    run_program(
        "--config-file", PROJECT / "configs" / "tensormask_R_50_FPN_1x.yaml",
        "--eval-only",
        "MODEL.WEIGHTS", "",
        "MODEL.DEVICE", "cpu",
        "DATASETS.TEST", "()",
        "MODEL.TENSOR_MASK.NUM_CLASSES", "7",
        "MODEL.TENSOR_MASK.ALIGNED_ON", "False",
        "OUTPUT_DIR", out_dir,
    )
    with open(out_dir / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["MODEL"]["TENSOR_MASK"]["NUM_CLASSES"] == 7
    assert cfg["MODEL"]["TENSOR_MASK"]["ALIGNED_ON"] is False
    assert cfg["MODEL"]["TENSOR_MASK"]["BIPYRAMID_ON"] is True


def test_missing_config_file_is_rejected_before_anything_is_written(tmp_path, capsys):
    missing = tmp_path / "missing.yaml"
    out_dir = tmp_path / "never"
    with pytest.raises(AssertionError) as info:
        run_program("--config-file", missing, "OUTPUT_DIR", out_dir)
    assert str(missing) in str(info.value)
    assert "does not exist" in str(info.value)
    assert not out_dir.exists()
    assert "Command Line Args: Namespace(" in capsys.readouterr().out


def test_unknown_tensormask_option_is_rejected(tmp_path):
    out_dir = tmp_path / "never"
    with pytest.raises(AssertionError) as info:
        run_program(
            "--config-file", PROJECT / "configs" / "tensormask_R_50_FPN_1x.yaml",
            "--eval-only",
            "MODEL.TENSOR_MASK.NOPE", "1",
            "OUTPUT_DIR", out_dir,
        )
    assert "MODEL.TENSOR_MASK.NOPE" in str(info.value)
    assert not out_dir.exists()
