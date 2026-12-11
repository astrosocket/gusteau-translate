"""
Generate GUSTEAU-style field listings of HDF5 files
"""

import argparse
import importlib.resources
import logging
import sys
from argparse import Namespace
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from pydantic.dataclasses import dataclass

import gusteau_translate

LOGGER = logging.getLogger("list_styles")


def parse_arguments(argv=None) -> Namespace:
    """Parse CLI arguments using argparse

    ```bash exec="on" result="bash"
    alchemize-recipes --help
    ```
    """
    if argv is None:
        # need to skip caller or it's picked up as the first positional argument
        argv = sys.argv[1:]

    description = """
    List the built-in style files with descriptions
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
        "--level",
        default=0,
        type=int,
        help="""
        Directory level to traverse. Common values are 0 (default, top-level only),
        1, 2. Passing -1 will traverse all levels.
        """,
    )

    parser.add_argument(
        "--no-descriptions",
        action="store_true",
        help="""
        Skip including the style descriptions in the output.
        """,
        dest="skip_desc",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=str,
        help="""
        Save to a destination file instead of printing to standard out.
        """,
    )

    parser.add_argument(
        "-f",
        "--format",
        default="md",
        choices=["md", "txt"],
        help="""
        Specify the output style. md - Markdown definition list, txt - plain list
        """,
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


@dataclass
class StyleMeta:
    path: Path
    description: list[str]


def get_styles(level: int) -> Iterable[tuple[str, StyleMeta]]:
    """Traverse the style file directory,"""

    max_level = np.inf if level < 0 else level

    style_traversable = importlib.resources.files("gusteau_translate").joinpath(
        "styles"
    )

    with importlib.resources.as_file(style_traversable) as style_dir:
        to_visit = dict.fromkeys(sorted(style_dir.iterdir(), reverse=True), 0)
        while to_visit:
            child, indent_level = to_visit.popitem()
            if indent_level > max_level:
                continue
            indent = "    " * indent_level
            if child.is_dir():
                LOGGER.debug(f"{indent}{child.stem}/\n{indent}: ")
                to_visit.update(
                    dict.fromkeys(
                        sorted(child.iterdir(), reverse=True), indent_level + 1
                    )
                )
                continue
            LOGGER.debug(f"{indent}{child.stem}\n")
            # only want to read the lines up to the version string
            text = child.read_text()
            lines = text.split("\n")
            LOGGER.debug(
                f"{indent}:  ",
            )
            nice_lines = []
            for line in lines:
                nice_line = line[1:].strip()
                nice_lines.append(nice_line)
                LOGGER.debug(f"{indent}  {nice_line}<br>")
                if "version:" in line.lower():
                    break
            LOGGER.debug("")
            yield child.stem, StyleMeta(child.relative_to(style_dir), nice_lines)


@runtime_checkable
class PrintFormat(Protocol):
    def __call__(
        styles: Iterable[tuple[str, StyleMeta]], *, skip_desc: bool = False
    ): ...


def print_md_format(
    styles: Iterable[tuple[str, StyleMeta]], *, skip_desc: bool = False
):
    """Print the style list in Markdown format"""
    current_parent = Path(".")
    parents = set()
    parents.add(current_parent)
    for style_name, meta in styles:
        parent = meta.path.parent
        if parent != current_parent and parent not in parents:
            current_parent = parent
            parents.add(parent)
            parent_indent = "    " * (len(current_parent.parents) - 1)
            LOGGER.info(f"{parent_indent}{current_parent}/")
            LOGGER.info(f"{parent_indent}:  ")
        indent = "    " * (len(meta.path.parents) - 1)
        LOGGER.info(f"{indent}{style_name}")
        if skip_desc:
            continue
        LOGGER.info(f"{indent}:  ")
        for line in meta.description:
            newline = "<br>" if line.endswith((".", "?", "!", ")", "}", "]")) else ""
            LOGGER.info(f"{indent}  {line}{newline}")
        LOGGER.info("")


def print_text_format(
    styles: Iterable[tuple[str, StyleMeta]], *, skip_desc: bool = False
):
    """Print the style list in plain format"""
    for _, meta in styles:
        style = f"{meta.path}"
        if not skip_desc:
            style = f"{style}: {' '.join(meta.description)}"
        LOGGER.info(style)


def print_styles(
    format_: Literal["md", "txt"],
    level: int,
    *,
    skip_desc: bool = False,
    formatter: PrintFormat | None = None,
):
    """Print the styles in the specified format"""

    styles = get_styles(level)

    match format_:
        case "md":
            print_md_format(styles, skip_desc=skip_desc)
        case "txt":
            print_text_format(styles, skip_desc=skip_desc)
        case _:
            if not isinstance(formatter, PrintFormat):
                raise ValueError(f"Don't understand the {format_} format!")
            formatter(styles)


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
    sysout_handler = logging.getLogger().handlers[0]

    args = parse_arguments(argv=argv)

    if args.output is not None:
        file_handler = logging.FileHandler(filename=args.output, mode="w")
        logger = logging.getLogger()
        file_handler.setFormatter(sysout_handler.formatter)
        logger.addHandler(file_handler)
        logger.removeHandler(sysout_handler)

    print_styles(args.format, args.level, skip_desc=args.skip_desc)


if __name__ == "__main__":
    sys.exit(cli())
