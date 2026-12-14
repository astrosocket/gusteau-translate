import logging
from pathlib import Path
from typing import Any, Literal, cast

import h5py
import numpy as np
import pytest
import ruamel.yaml as pyyaml
from hypothesis import given, note
from hypothesis import strategies as st

import gusteau_translate.cli.prepare_gizmo as prepare


@pytest.mark.parametrize(
    ("argv", "message"),
    [(["--help"], "help"), (["--version"], "part of gusteau-translate")],
)
def test_parse_helpversion_arguments(
    capsys: pytest.CaptureFixture[str], argv: list[str], message: str
):
    with pytest.raises(SystemExit):
        prepare.parse_arguments(argv)
    captured = capsys.readouterr()
    assert message in captured.out


@pytest.mark.parametrize(
    ("argv", "level"),
    [
        (["-v"], logging.DEBUG),
        (["-vv"], logging.DEBUG),
        (["-vvv"], logging.DEBUG),
        (["-vq"], logging.INFO),
        (["-q"], logging.WARNING),
        (["-qq"], logging.ERROR),
        (["-v", "-v"], logging.DEBUG),
    ],
)
def test_parse_verbosity_argument(argv, level: int):
    argv.append("tmp.yml")
    prepare.parse_arguments(argv)
    logger = logging.getLogger("prepare_gizmo")
    assert logger.level == level


@given(
    st.none() | st.sampled_from([".", "tests/mock_gizmo_sim"]) | st.integers(),
    st.none() | st.sampled_from([".", "tests/mock_gizmo_sim"]) | st.integers(),
)
def test_parse_base_snapshot_argument(base_dir, snap_dir):
    argv = []
    if base_dir is not None:
        argv.extend(["-b", f"{base_dir}"])
    if snap_dir is not None:
        argv.extend(["--snapshots", f"{snap_dir}"])
    argv.append("tmp.yml")

    note(f"{argv=}")

    args = prepare.parse_arguments(argv)
    base = args.base
    base = "None" if base is None else base.strip()
    snapshots = args.snapshots
    snapshots = "None" if snapshots is None else snapshots.strip()

    note(f"{base=}")
    note(f"{snapshots=}")

    assert base == str(base_dir)
    assert snapshots == str(snap_dir)


@given(
    st.none() | st.from_regex(r"(/|\w)+?((/|\w|-)\w+)*", fullmatch=True) | st.integers()
)
def test_parse_style_argument(style):
    argv = []
    if style is not None:
        if len(f"{style}".split(" ")) > 1:
            raise AssertionError(f"{style=}")
        argv.extend(["--style", f"{style}"])
    argv.append("tmp.yml")

    note(f"{argv=}")

    args = prepare.parse_arguments(argv)

    argstyle = "None" if args.style is None else str(args.style)

    assert argstyle == str(style)


@pytest.mark.skip("Not yet implemented")
def test_parse_log_argument(): ...


@pytest.mark.skip("Not yet implemented")
def test_parse_output_argument(): ...


@pytest.fixture(scope="session")
def mock_outputs(tmp_path_factory):
    return tmp_path_factory.mktemp("mock_outputs")


def write_temp_snapshots(
    mock_outputs,
    dirname: str,
    field: str,
    value: int,
    type_: Literal["attribute", "PartType0", "PartType4"],
):

    rng = np.random.default_rng()
    output = mock_outputs / dirname
    output.mkdir(parents=True, exist_ok=True)
    for snap in range(5):
        with h5py.File(output / f"snap_{snap}.hdf5", "w") as snapfile:
            header = snapfile.require_group("Header")
            pt = cast(h5py.Group, snapfile.require_group(type_))
            match type_:
                case "attribute":
                    header.attrs[field] = value
                case "PartType0" | "PartType4":
                    pt.create_dataset(field, data=rng.normal(size=(10, value)))
                case _:
                    raise ValueError(f"Don't understand {type_=}!")
    return mock_outputs


@pytest.mark.parametrize(
    ("dirname", "field", "value", "type_", "style"),
    [
        ("Flag_metal11", "Flag_Metals", 11, "attribute", "fire-11"),
        ("Flag_metal15", "Flag_Metals", 15, "attribute", "fire-15"),
        ("gas_metal15", "Metallicity", 15, "PartType0", "fire-15"),
        ("star_metal15", "Metallicity", 15, "PartType4", "fire-15"),
        ("gizmo", "GIZMO_version", 2021, "attribute", "gizmo"),
        # expected "failures"
        ("bad_flag_moo", "Flag_Mootals", 15, "attribute", "fire-11"),
        ("bad_flag_14", "Flag_Metals", 14, "attribute", "gizmo"),
        ("bad_gizmo", "GISMO_version", 2021, "attribute", "fire-11"),
    ],
)
def test_determine_style(
    mock_outputs,
    dirname: str,
    field: str,
    value: int,
    type_: Literal["attribute", "PartType0", "PartType4"],
    style: Literal["fire-11", "fire-15", "gizmo"],
):

    output_dir = write_temp_snapshots(
        mock_outputs, f"output_{dirname}", field, value, type_
    )

    test_style = prepare.determine_style_from_snapshot(output_dir / f"output_{dirname}")
    assert style == test_style


@pytest.mark.parametrize(
    ("dirname", "field", "value", "type_", "style"),
    [
        ("base/output", "Flag_Metals", 15, "attribute", "fire-15"),
        ("bases/outputs", "Flag_Metals", 11, "attribute", "fire-11"),
    ],
)
def test_determine_style_from_base(
    mock_outputs,
    dirname: str,
    field: str,
    value: int,
    type_: Literal["attribute", "PartType0", "PartType4"],
    style: Literal["fire-11", "fire-15", "gizmo"],
):
    output_dir = write_temp_snapshots(mock_outputs, dirname, field, value, type_)
    base = (output_dir / dirname).parent
    assert style == prepare.determine_style_from_snapshot(None, base=base)
    assert "gizmo" == prepare.determine_style_from_snapshot(
        None,
    )


def test_full():
    base = "tests/mock_gizmo_sim"
    prepare.cli([f"-b {base}", f"{base}/tmp.yml"])
    yaml = pyyaml.YAML(typ="safe", pure=True)
    tmp_path = Path(base) / "tmp.yml"
    exp_path = Path(base) / "expected.yml"
    exp_text = exp_path.read_text().replace("$BASE", str(Path(base).resolve()))
    tmp = yaml.load(tmp_path)
    exp = yaml.load(exp_text)

    def _recursive_test(tmp: Any, exp: Any) -> bool:
        # print(f"Testing {tmp} {exp}")
        if not isinstance(tmp, type(exp)):
            return False
        if isinstance(tmp, dict):
            if len(tmp.keys() ^ exp.keys()):
                return False
            return all(_recursive_test(tmp[k], exp[k]) for k in tmp)
        if isinstance(tmp, list):
            return all(_recursive_test(t, e) for t, e in zip(tmp, exp, strict=True))
        return tmp == exp

    assert _recursive_test(tmp, exp)
