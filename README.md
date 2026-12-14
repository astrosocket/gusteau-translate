# GUSTEAU-Translate

[![PyPI](https://img.shields.io/pypi/v/gusteau-translate)](https://pypi.org/project/gusteau-translate)
[![Supported Python Versions](https://img.shields.io/pypi/pyversions/gusteau-translate)](https://pypi.org/project/gusteau-translate/)

<!--- Tests and style --->

<!-- [![Tested with Hypothesis](https://img.shields.io/badge/hypothesis-tested-brightgreen.svg)](https://hypothesis.readthedocs.io/) -->
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json)](https://github.com/charliermarsh/ruff)

Demo translation software for Project GUSTEAU

View the documentation at <https://gusteau-translate.readthedocs.io>.

See the GUSTEAU specification at <https://gusteau-spec.readthedocs.io>.

Supported by the National Science Foundation through [Award 2513426](https://www.nsf.gov/awardsearch/show-award/?AWD_ID=2513426).

## Requirements

<!-- --8<-- [start:requirements] -->

[![Supported Python Versions](https://img.shields.io/pypi/pyversions/gusteau-translate)](https://pypi.org/project/gusteau-translate/) is required.
Python versions outside this range may work, but their usage is not supported, and at least some features are >Python 3.13.

### Python packages

- `numpy` - required for core routines
- `h5py` - required for reading and saving snapshot data
- `unyt` - required for unit conversion
- `tomlkit` - required for reading toml-based style files
- `ruamel-yaml` - required for reading yaml-based style files
- `pydantic` - required for validating translations
- `natsort` - required for correctly handling multipart files
- `packingcubes` - required for sorting the data and generating the packingcubes structure.
  Note that `packingcubes` is lazily imported in python 3.15+, so while it is not yet an optional package, it may be in the future.
- `astropy` & `scipy` - required for correcting /Header.Time values that contain scale-factors instead of the actual time
  `scipy` is required by `astropy` for this, we do not use it directly.
  (It's part of the "recommended" dependencies, but since we don't need any of the others, we'll just require `scipy` directly).

<!-- --8<-- [end:requirements] -->

## Example Usage

GUSTEAU-Translate has a CLI via the `alchemize` command[^alchemize]:

``` sh
alchemize -t style INPUT OUTPUT
```

which will translate the `INPUT` HDF5 snapshot using the specified `style`(see below), saving a GUSTEAU formatted snapshot to `OUTPUT`.
The output file will be then validated against the GUSTEAU specification.

You can optionally skip the validation or translation steps by passing `--to/--translate-only` or `--vo/--validate-only`, if, e.g., you are testing GUSTEAU creation directly.

> [!NOTE]
> Multipart _input_ files that do not use virtual datasets should be specified via a psuedo-glob pattern.
> For example, if you have `snapshot_XXX.0.hdf5`, `snapshot_XXX.1.hdf5`, etc., you would specify the input file as `snapshot_XXX` (notice no .0, .hdf5).
>
> Mulitpart _output_ files can be specified via the `--num-partfiles` option, which will produce `$num_partfiles + 1` outputs.
> The output files will look like `output.hdf5`, `output.0.hdf5`, `output.1.hdf5`, etc. 
> `output.hdf5` will contain virtual datasets comprised of the datasets in the partfiles.

As always, you can specify `--help` to get the available options.

### Including `packingcubes`

You can additionally run the [`packingcubes`](https://packingcubes.readthedocs.io) software as part of the translation pipeline via `-p/--packingcubes`.
This will spatially sort the data (currently all particle groups listed in `/Header.ParticleNames` in the output file) and save the `ParticleCubes`/`PackedTree` information at the same time it translates it.

This adds a little bit of time to the startup (for the initial cubing) and will use more memory while running.
The contribution to the final snapshot size should be pretty minimal though; an EAGLE snapshot was actually _smaller_ in GUSTEAU format.

## Available Styles

The current available styles are

- `swift-eagle` - for converting [SWIFT](https://swift.strw.leidenuniv.nl/)-style snapshots[^swift-style]
- `illustrisTNG` - for converting [IllustrisTNG](www.tng-project.org/)-style snapshots


## Note on compatability/testing

While we are planning extensive testing on many simulations and snapshots, for the time being we have only tested on the following:
* Swift-style
  * The L25n256/CV/CV_3/snapshot_090 from [CAMELS](https://camels.readthedocs.io/en/latest/snapshots.html)
* Illustris
  * The L25n256/CV/CV_3/snapshot_090 from [CAMELS](https://camels.readthedocs.io/en/latest/snapshots.html)
  * TNG100-1, 2, & 3 and TNG50-4 from the [IllustrisTNG project](https://www.tng-project.org/data/)
* Gizmo/FIRE-2
  * FIRE-2 core/m12(b, i)_res7100 from the [public release](https://users.flatironinstitute.org/~mgrudic/fire2_public_release/). (Technically the local metaldiff copy, which should be identical)
  * FIRE-altdm (FIRE-2 based, private)

Please let us know the results if you've tested elsewhere!


[^alchemize]: `gusteau-alchemize` and `gusteau-translate` also map to the same command.
[^swift-style]: This style was built off of the snapshots from the EAGLE simulation as found at [CAMELS](https://camels.readthedocs.io) and so is based on SWIFT v1.0.0
