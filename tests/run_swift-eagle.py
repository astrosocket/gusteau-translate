import sys

from gusteau_translate import cli

sys.exit(
    cli(
        [
            "-vvf",  # debug level verbosity + force overwrite
            # "--diagnostic",
            "-t",
            "swift-eagle",
            "--packing-cubes",
            "tests/swift-eagle.hdf5",
            "tests/gusteau.hdf5",
        ]
    )
)
