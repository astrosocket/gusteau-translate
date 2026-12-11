"""
Generate GUSTEAU-style field listings of HDF5 files
"""

import argparse
import logging
import sys
from argparse import Namespace
from enum import Enum, auto

import h5py

import gusteau_translate

LOGGER = logging.getLogger("gls")


def parse_arguments(argv=None) -> Namespace:
    """Parse CLI arguments using argparse

    ```bash exec="on" result="bash"
    alchemize-ls --help
    ```
    """
    if argv is None:
        # need to skip caller or it's picked up as the first positional argument
        argv = sys.argv[1:]

    description = """
    Generate GUSTEAU-style field listings of HDF5 files
    """
    parser = argparse.ArgumentParser(
        description=description,
    )

    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="increase output verbosity",
    )

    parser.add_argument(
        "-q", "--quiet", action="count", help="decrease output verbosity", default=0
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"part of gusteau-translate: {gusteau_translate.__version__}",
    )

    parser.add_argument(
        "-l",
        "--with-links",
        action="count",
        default=0,
        help="Include soft links (-l), all links (-ll)",
    )

    parser.add_argument(
        "input",
        help="Path to the input snapshot file",
        type=str,
        metavar="input-snapshot",
    )

    args = parser.parse_args(argv)

    verbosity = args.verbose - args.quiet

    loglvl = LOGGER.level
    if verbosity >= 1:
        loglvl = logging.DEBUG
    elif verbosity >= 0:
        loglvl = logging.INFO
    elif verbosity >= -1:
        loglvl = logging.WARNING
    elif verbosity < -1:
        loglvl = logging.ERROR
    LOGGER.setLevel(loglvl)

    return args


def list_file(filepath: str, *, with_links: int = 0):
    """Traverse the file, logging contents in GUSTEAU format"""

    class h5type(Enum):
        ATTR = auto()
        DATA = auto()
        GRP = auto()
        SOFT = auto()
        EXT = auto()

    def visit_item(
        name: str,
        obj: h5py.Group
        | h5py.Dataset
        | h5py.HardLink
        | h5py.SoftLink
        | h5py.ExternalLink,
    ):
        # assuming lexicographic traversal!
        # so /Group comes before /Group/Dataset
        if isinstance(obj, h5py.HardLink):
            # ignoring hard links
            return
        if isinstance(obj, h5py.SoftLink | h5py.ExternalLink):
            metadata[name] = (
                h5type.SOFT if isinstance(obj, h5py.SoftLink) else h5type.EXT
            )
        else:
            metadata[name] = h5type.GRP if isinstance(obj, h5py.Group) else h5type.DATA
            for a_name in obj.attrs:
                a_path = f"{name}.{a_name}"
                metadata[a_path] = h5type.ATTR

    metadata: dict[str, h5type] = {}
    with h5py.File(filepath, "r") as file:
        file.visititems(visit_item)
        # we visit everything a second time because visititems doesn't tell us if
        # the object is a soft link
        # The second time through should override soft link item types
        file.visititems_links(visit_item)

    for path, type_ in metadata.items():
        if with_links < 2 and type_ == h5type.EXT:
            continue
        if with_links < 1 and type_ == h5type.SOFT:
            continue
        LOGGER.info(f"{path}{'/' if type_ == h5type.GRP else ''}")


def cli(argv: list[str] | None = None):
    """Run the command-line interface

    Parameters
    ----------
    argv:
        List of command line arguments in [sys.argv][sys.argv] format.
    """
    logging.basicConfig(
        stream=sys.stdout,
        format="",
    )

    args = parse_arguments(argv=argv)

    list_file(args.input, with_links=args.with_links)


if __name__ == "__main__":
    sys.exit(cli())
