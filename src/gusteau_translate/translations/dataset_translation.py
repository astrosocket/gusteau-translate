import itertools
import logging
import numbers
import typing
import warnings
from dataclasses import KW_ONLY, InitVar, dataclass, field
from pathlib import Path
from typing import Annotated, Literal, cast

import h5py
import h5py._hl.filters
import numpy as np
from annotated_types import MultipleOf
from pydantic import BaseModel, NonNegativeInt, PositiveInt
from unyt.array import unyt_quantity
from unyt.unit_registry import UnitRegistry

from ..base_steps.base import LoadStep, SaveStep
from ..cells import CellsMetadata, CellStructure, _create_virtual_dataset_from_cells
from ..config import LOGGER_NAME, FilterInfo, compression_type
from ..pipeline import NextStep
from ..translation_base import (
    FieldTranslation,
    TranslationClassError,
    TranslationContext,
    TranslationError,
    TranslationPipeline,
    TranslationStep,
)
from .misc_translation import SkipTranslation

LOGGER = logging.getLogger(LOGGER_NAME)


def _validate_columns(columns: int | slice | None) -> int | slice | None:
    if columns is None:
        return None
    if not isinstance(columns, (int, slice)):
        raise ValueError(
            f"Only integer or slices are supported. Provided {type(columns)}"
        )
    return columns


def particle_group_from_output_path(output_path: str) -> str:
    return output_path[1:].split("/")[0]


def _add_options_to_proplist(  # noqa: C901
    *,
    plist: h5py.h5p.PropDCID | None = None,
    shape,
    dtype,
    chunks,
    maxshape,
    external,
    fill_time=None,
    compression: compression_type | None = None,
    compression_opts: NonNegativeInt
    | tuple[
        Literal["ec", "nn"],
        Annotated[PositiveInt, MultipleOf(2)],
    ]
    | None = None,
    scaleoffset: NonNegativeInt | bool | None = None,
    shuffle: bool | None = None,
    fletcher32: bool | None = None,
) -> h5py.h5p.PropDCID:
    """Add options to property list

    Custom implementation of fill_dcpl to fill the filter pipeline of a proplist.
    Necessary due to h5py's inability to use both fletcher32 and scale_offset
    filters in the high-level API

    Undocumented and subject to change without warning
    """
    plist = h5py._hl.filters.fill_dcpl(
        # arguments we will pass to the original
        plist=plist or h5py.h5p.create(h5py.h5p.DATASET_CREATE),
        shape=shape,
        dtype=dtype,
        chunks=chunks,
        maxshape=maxshape,
        external=external,
        fill_time=fill_time,
        # arguments we'll override manually
        compression=None,
        compression_opts=None,
        shuffle=None,
        fletcher32=None,
        scaleoffset=None,
    )

    if scaleoffset:
        if dtype.kind == "f":
            if scaleoffset is True:
                raise ValueError(
                    "Integer scale_offset_filter must be provided"
                    " for floating point types"
                )
            plist.set_scaleoffset(h5py.h5z.SO_FLOAT_DSCALE, scaleoffset)
        elif dtype.kind in ("u", "i"):
            scaleoffset = (
                h5py.h5z.SO_INT_MINBITS_DEFAULT if scaleoffset is True else scaleoffset
            )
            plist.set_scaleoffset(h5py.h5z.SO_INT, scaleoffset)
        else:
            raise TypeError(
                "Scale offset filter is only supported for integer/floating point types"
            )

    if shuffle:
        plist.set_shuffle()

    match compression:
        case "gzip":
            if isinstance(compression_opts, tuple):
                raise ValueError(
                    "Only integer compression options or None are supported for gzip"
                )
            gzip_level = (
                h5py._hl.filters.DEFAULT_GZIP
                if compression_opts is None
                else (compression_opts if compression_opts in range(10) else -1)
            )
            if gzip_level < 0:
                raise ValueError(
                    "Only integers within 0-9 are allowed"
                    f" (provided {compression_opts})"
                )
            plist.set_deflate(gzip_level)
        case "lzf":
            if compression_opts is not None:
                raise ValueError("LZF accepts no compression options")
            plist.set_filter(h5py.h5z.FILTER_LZF, h5py.h5z.FLAG_OPTIONAL)
        case "szip":
            compression_opts = (
                h5py._hl.filters.DEFAULT_SZIP
                if compression_opts is None
                else compression_opts
            )
            err_msg = (
                "SZIP options must be a 2-tuple ('ec'|'nn', even integer in (0, 32])"
            )
            if not isinstance(compression_opts, tuple):
                raise TypeError(err_msg)
            szmethod, szpix = compression_opts
            if szmethod not in ("ec", "nn") or not (0 < szpix <= 32 and szpix % 2 == 0):
                raise ValueError(err_msg)
            szmethod = (
                h5py.h5z.SZIP_EC_OPTION_MASK
                if szmethod == "ec"
                else h5py.h5z.SZIP_NN_OPTION_MASK
            )
            plist.set_filter(szmethod, szpix)
        case None:
            pass
        case _:
            # strictly disallow unknown filters
            if isinstance(compression, str):
                raise ValueError(f"Unknown compression filter: {compression}")
            compression = (
                (compression,) if not isinstance(compression, tuple) else compression
            )
            for comp in compression:
                if isinstance(comp, int):
                    if not h5py.h5z.filter_avail(comp):
                        raise ValueError(f"Unknown compression filter: {comp}")
                    if not isinstance(compression_opts, tuple):
                        raise ValueError(
                            f"compression_opts for unknown filter {comp}"
                            " must be a tuple of UINTs"
                            "\nSet this in explicitly in the style file."
                        )
                    comp = FilterInfo(
                        filter_code=comp,
                        flags=h5py.h5z.FLAG_OPTIONAL,
                        aux=compression_opts,
                        name="unknown",
                    )
                plist.set_filter(comp.filter_code, comp.flags, comp.aux)

    if fletcher32:
        plist.set_fletcher32()

    return plist


@dataclass
class DatasetTranslation(FieldTranslation):
    _: KW_ONLY
    columns: int | slice | None = None
    """
    Index or slice of indices representing the column(s) in the 2D dataset to load
    1D datasets or datasets that use all the columns should specify None
    """
    compression: compression_type | None = None
    """Compression used by this dataset"""
    compression_opts: (
        NonNegativeInt
        | tuple[
            Literal["ec", "nn"],
            Annotated[NonNegativeInt, MultipleOf(2)],
        ]
        | None
    ) = None
    """Compression options used by this dataset"""
    scale_offset_filter: NonNegativeInt | bool | None = None
    """Whether to apply the scale offset filter to this dataset
    Default is to use the source dataset's scale_offset value
    """
    shuffle_filter: bool | None = None
    """Whether to apply the shuffle filter to this dataset
    Default is to use the source dataset's shuffle_filter flag
    """
    fletcher32_filter: bool | None = None
    """Whether to apply the shuffle filter to this dataset
    Default is to use the source dataset's fletcher32_filter flag
    """
    chunks: tuple[int, ...] | bool | None = None
    """
    Chunk division used by dataset. 
    Default is to use the source dataset's chunks, accounting for self.columns.
    Set to `True` to have h5py compute them automatically
    """
    maxshape: tuple[PositiveInt, ...] | None = None
    """
    maxshape used by dataset.
    Default is to use the source dataset's maxshape
    """

    name_mapping: dict[str, str | Literal["[skip]"] | Literal["[ignore]"]] = field(
        default_factory=dict
    )
    """
    Mapping of names to outcomes. 
    Attribute names that are not included are mapped identically
    Alternatively, map to a valid GUSTEAU attribute name (only containing 
    A-Za-z0-9_) to change the attribute name or "[skip]" to skip translating
    the attribute or "[ignore]" to skip processing the attribute.
    """

    def __post_init__(
        self,
    ):
        self.columns = _validate_columns(self.columns)
        if self.columns is not None and "[" not in self.input_description:
            self.input_description += f"[:, {self.columns}]"
        self.pipeline.append(DatasetLoadStep())
        self.pipeline.append(DatasetSaveStep())
        if self.input_path != self.output_path or self.name_mapping:
            self.pipeline.append(MoveDatasetAttributesStep())

    @property
    def name(self) -> str:
        return Path(self.output_path).stem


@dataclass
class ParticleDatasetTranslation(DatasetTranslation):
    _: KW_ONLY
    description: str | None = None
    units: str | None = None
    is_comoving: bool | None = None
    conversion_factor_cgs: typing.SupportsFloat | None = None
    conversion_factor_physcgs: typing.SupportsFloat | None = None
    phys_CGS_expression: str | None = None
    lossy_compression: str | None = None
    U_I: typing.SupportsFloat | None = None
    U_L: typing.SupportsFloat | None = None
    U_M: typing.SupportsFloat | None = None
    U_T: typing.SupportsFloat | None = None
    U_t: typing.SupportsFloat | None = None
    a_scale: typing.SupportsFloat | None = None
    h_scale: typing.SupportsFloat | None = None

    def __post_init__(
        self,
    ):
        super().__post_init__()
        # Shouldn't use these if dataset already has units...
        self.pipeline.append(MakeParticleAttributesStep())


@dataclass
class ConstantDatasetTranslation(DatasetTranslation):
    """Dataset with constant value and copied attributes

    Use `like_dataset` (alias for `input_path`) to set the location for attribute,
    compression, chunking, etc. copying. Value will always be array of same
    length/dtype/etc. but all entries are equal to `constant`
    """

    _: KW_ONLY
    constant: numbers.Number
    like_dataset: InitVar[str | None] = None
    """Alias for input_path (overrides input path)"""

    def __post_init__(self, like_dataset: str | None):
        super().__post_init__()
        old_input = self.input_path
        self.input_path = like_dataset if like_dataset else self.input_path
        if self.input_description == f"From {old_input}":
            self.input_description = (
                f"Constructed a la {like_dataset} with constant {self.constant}"
            )

    @property
    def value(self):
        return self._value * 0 + self.constant

    @value.setter
    def value(self, new_value):
        self._value = new_value


@dataclass
class ConstantParticleDatasetTranslation(
    ConstantDatasetTranslation, ParticleDatasetTranslation
):
    """Particle dataset with constant value and copied attributes

    Use `like_dataset` (alias for `input_path`) to set the location for attribute,
    compression, chunking, etc. copying. Value will always be array of same
    length/dtype/etc. but all entries are equal to `constant`
    """


class _DatasetOptions(BaseModel):
    """Class containing possible dataset options"""

    _: KW_ONLY
    compression: compression_type | None = None
    """Dataset compression. Defaults to None"""
    compression_opts: (
        NonNegativeInt
        | tuple[
            Literal["ec", "nn"],
            Annotated[NonNegativeInt, MultipleOf(2)],
        ]
        | None
    )
    """Dataset compression options."""
    scale_offset_filter: NonNegativeInt | None
    """Dataset scale offset filter."""
    shuffle_filter: bool
    """Dataset shuffle filter."""
    fletcher32_filter: bool
    """Dataset fletcher32 filter"""
    chunks: tuple[int, ...] | None
    """Dataset chunks. Default is None"""
    filter_ids: tuple[int, ...]
    """The numeric filter IDs (as stored in the file) of the filters in use."""
    filter_names: tuple[str, ...]
    """The string names (as stored in the file) of the filters in use."""


def _get_actual_dataset_properties(dataset: h5py.Dataset) -> _DatasetOptions:
    """Get actual dataset options, regardless of virtual dataset status

    If indata is a _virtual_ dataset, the various fields like compression and
    fletcher32 are not filled, even if the fields on the subdatasets are.
    This makes sense in the general case, where a virtual dataset could be
    created from sources with heterogenous attributes. We can generally assume,
    however, that our combined datasets will share their attributes. So
    `vsource.compression` will be the same for all vsources.

    So if we have a virtual dataset, we should grab the attributes from the first
    source dataset when reading in the attributes.

    Parameters
    ----------
    dataset: h5py.Dataset
        The dataset to get the properties from

    Returns
    -------
    :_DatasetOptions
        Collection of properties from dataset or the first source dataset
    """
    if dataset.is_virtual:
        # do stuff
        vsources = dataset.virtual_sources()[0]
        file_name = vsources.file_name
        dset_name = vsources.dset_name
        with h5py.File(file_name) as file:
            source = cast(h5py.Dataset, file[dset_name])
            return _DatasetOptions(
                compression=source.compression,
                compression_opts=source.compression_opts,
                scale_offset_filter=source.scaleoffset,
                shuffle_filter=source.shuffle,
                fletcher32_filter=source.fletcher32,
                chunks=source.chunks,
                filter_ids=source.filter_ids,
                filter_names=source.filter_names,
            )

    return _DatasetOptions(
        compression=dataset.compression,
        compression_opts=dataset.compression_opts,
        scale_offset_filter=dataset.scaleoffset,
        shuffle_filter=dataset.shuffle,
        fletcher32_filter=dataset.fletcher32,
        chunks=dataset.chunks,
        filter_ids=dataset.filter_ids,
        filter_names=dataset.filter_names,
    )


def _load_directly(
    indata: h5py.Dataset,
    shape: tuple[int, ...],
    new_length: int,
    max_index: int,
    new_type: np.dtype | str,
    columns: slice | int | None = None,
) -> np.ndarray:
    if isinstance(columns, slice) and columns.step is not None and columns.step > 1:
        # See https://forum.hdfgroup.org/t/performance-reading-data-with-non-contiguous-selection/8979/2
        # for a possible workaround for non-contiguous slices that we could
        # implement in the future...
        warnings.warn(
            message=(
                "Non-contiguous slice detected!"
                " Non-contiguous slices are known to use significantly more memory"
                " and time. This may cause OOM errors!"
            ),
            stacklevel=2,
        )
    if len(shape) < 2:
        value = np.empty(shape=(new_length,), dtype=new_type)
        indata.read_direct(value, np.s_[:max_index])
        return value
    columns = np.s_[:] if columns is None else columns
    temp = np.empty((1, *shape[1:]))
    new_shape = (new_length, *temp[:, columns].shape[1:])
    value = np.empty(shape=new_shape, dtype=new_type)
    indata.read_direct(value, np.s_[:max_index, columns])
    return value


@dataclass
class DatasetLoadStep(LoadStep):
    """Load the dataset from field.input_path

    Note
    ----
    Will set the equivalent field attributes (e.g. `field.chunked`) from the
    dataset
    """

    def __call__(self, context: TranslationContext, next_step: NextStep):
        field = context.field
        if not isinstance(field, DatasetTranslation):
            raise TranslationClassError(step=self, field=field)
        if field.input_path not in context.infile:
            if field._required:
                raise TranslationError(
                    f"Required dataset {field.input_path} not found!"
                )
            LOGGER.debug(
                f"Optional dataset {field.input_path} not present. Nothing to translate"
            )
            return
        LOGGER.debug(f"Loading dataset {field.input_path}")
        indata = cast(h5py.Dataset, context.infile[field.input_path])
        if field.columns is not None and len(indata.shape) < 2:
            raise TranslationError("Attempting to load 1D dataset as 2D")
        shape = indata.shape
        new_length = 1 if context.options.diagnostic else shape[0]
        max_index = 1 if context.options.diagnostic else shape[0] + 1
        new_type = indata.dtype if field.dtype is None else field.dtype

        field.value = _load_directly(
            indata, shape, new_length, max_index, new_type, field.columns
        )

        # get generic dataset settings
        generic_settings = context.translation.gusteau.dataset_defaults
        actual_settings = _get_actual_dataset_properties(indata)

        # default to gzip compression if none applied
        in_compression = (
            generic_settings.compression
            if actual_settings.compression is None
            else actual_settings.compression
        )

        field.compression = (
            in_compression if field.compression is None else field.compression
        )
        if field.compression == "unknown":
            # need to read the filter ids/filter_names field
            field.compression = tuple(
                i
                for i, name in zip(
                    actual_settings.filter_ids,
                    actual_settings.filter_names,
                    strict=True,
                )
                if name not in ["scaleoffset", "shuffle", "deflate", "fletcher32"]
            )

        in_options = (
            generic_settings.compression_opts
            if actual_settings.compression_opts is None
            else actual_settings.compression_opts
        )
        field.compression_opts = (
            in_options if field.compression_opts is None else field.compression_opts
        )

        in_offset = (
            generic_settings.scale_offset_filter
            if actual_settings.scale_offset_filter is None
            else actual_settings.scale_offset_filter
        )
        field.scale_offset_filter = (
            in_offset
            if field.scale_offset_filter is None
            else field.scale_offset_filter
        )
        in_shuffle = (
            actual_settings.shuffle_filter
            if generic_settings.shuffle_filter is None
            else generic_settings.shuffle_filter
        )
        field.shuffle_filter = (
            in_shuffle if field.shuffle_filter is None else field.shuffle_filter
        )
        in_fletcher = (
            actual_settings.fletcher32_filter
            if generic_settings.fletcher32_filter is None
            else generic_settings.fletcher32_filter
        )
        field.fletcher32_filter = (
            in_fletcher if field.fletcher32_filter is None else field.fletcher32_filter
        )

        in_chunks = (
            actual_settings.chunks
            if generic_settings.chunks is None
            else generic_settings.chunks
        )

        field.chunks = in_chunks if field.chunks is None else field.chunks
        if isinstance(field.chunks, tuple):
            chunk_height = 1 if context.options.diagnostic else field.chunks[0]
            if field.columns is not None:
                field.chunks = (
                    (chunk_height,)
                    if isinstance(field.columns, int)
                    else (chunk_height, len(np.arange(shape[1])[field.columns]))
                )
            else:
                field.chunks = (chunk_height, *field.chunks[1:])

        # Special case: the maxshape property always exists, but if we pass it
        # to create_dataset, the new dataset will automatically get chunked
        # layout. So we copy it only if it is different from shape.
        field.maxshape = (
            indata.maxshape
            if field.maxshape is None and indata.maxshape != indata.shape
            else field.maxshape
        )
        next_step(context)


def _save_dataset_part(
    field: DatasetTranslation, outfile: h5py.File, *, sub_data: np.ndarray | None = None
) -> h5py.Dataset:
    """Save dataset to specified file"""

    sub_data = field.value if sub_data is None else sub_data

    dcpl = _add_options_to_proplist(
        shape=sub_data.shape,
        dtype=field.value.dtype,
        chunks=field.chunks,
        maxshape=field.maxshape,
        external=None,
        compression=field.compression,
        compression_opts=field.compression_opts,
        scaleoffset=field.scale_offset_filter,
        shuffle=field.shuffle_filter,
        fletcher32=field.fletcher32_filter,
    )
    return outfile.create_dataset(name=field.output_path, data=sub_data, dcpl=dcpl)


def _populate_min_max(
    field: ParticleDatasetTranslation,
    max_pos: np.ndarray,
    min_pos: np.ndarray,
    index_bounds: np.ndarray,
):
    if "Coordinates" not in field.output_path:
        raise TranslationError(
            f"Attempting to populate min/max positions from {field} instead of"
            "Coordinates!"
        )
    for i, (imin, imax) in enumerate(itertools.pairwise(index_bounds)):
        if imin == imax:
            continue
        sub_data = field.value[imin:imax, :]
        # Note, numpy 2.6 is expected to heve minmax which can combine these calls
        min_pos[i, :] = np.min(sub_data, axis=0)
        max_pos[i, :] = np.max(sub_data, axis=0)


def _get_cell_structure(
    field: ParticleDatasetTranslation,
    outfile: h5py.File,
    cells: CellsMetadata,
    num_partfiles: int,
) -> CellStructure:
    """Get cell structure from output file, creating it if does not exist"""
    cells_grp = outfile["/Cells"]
    particle_group = particle_group_from_output_path(field.output_path)
    if particle_group in cells_grp["Counts"]:
        return CellStructure.from_cells_group(cells_grp, particle_group)

    indices = cells.Indices.setdefault(particle_group, np.atleast_1d(0))
    index_bounds = np.pad(indices, pad_width=(0, 1), constant_values=len(field.value))
    counts = np.diff(index_bounds)
    total = sum(counts)
    files = np.zeros_like(counts)
    offsets = np.zeros_like(counts)
    max_pos = np.full((cells.nr_cells, 3), fill_value=-np.inf, dtype=float)
    min_pos = np.full_like(max_pos, fill_value=np.inf)

    _populate_min_max(field, max_pos, min_pos, index_bounds)

    particles_per_file = total / num_partfiles
    file_num = 0
    running_particle_count = 0
    file_counts = np.zeros((num_partfiles,), dtype=np.int64)
    for i in range(cells.nr_cells):
        files[i] = file_num
        offsets[i] = running_particle_count
        running_particle_count += counts[i]
        next_cell_count = counts[i + 1] if i + 1 < cells.nr_cells else 0
        if running_particle_count + next_cell_count > 1.1 * particles_per_file:
            file_counts[file_num] = running_particle_count
            file_num += 1
            file_num %= num_partfiles
            running_particle_count = file_counts[file_num]

    cells_grp["Counts"][particle_group] = counts
    cells_grp["Files"][particle_group] = files
    if "Indices" in cells_grp and particle_group not in cells_grp["Indices"]:
        # Need to ensure packingcubes didn't already save it
        cells_grp["Indices"][particle_group] = indices
    cells_grp["MaxPositions"][particle_group] = max_pos
    cells_grp["MinPositions"][particle_group] = min_pos
    cells_grp["OffsetsInFile"][particle_group] = offsets

    return CellStructure(
        counts=counts,
        files=files,
        indices=indices,
        max_pos=max_pos,
        min_pos=min_pos,
        offsets=offsets,
    )


def _save_dataset_with_cells(field: DatasetTranslation, context: TranslationContext):
    """Do the actual dataset saving, including cells and multipart handling"""

    if not isinstance(field, ParticleDatasetTranslation):
        # No special handling for non-particle datasets, save directly
        _save_dataset_part(field, context.outfile)
        return

    num_partfiles = len(context.partfile_paths)

    structure = _get_cell_structure(
        field, context.outfile, context.cells, num_partfiles
    )

    if num_partfiles == 1:
        # skip creating the sub_data (which would just be a duplicate of field.value)
        _save_dataset_part(field, context.outfile)
        return

    for file_num in range(num_partfiles):
        cells_in_file = [cell for cell in structure if cell.file == file_num]
        sub_shape = field.value.shape
        sub_shape = (sum(cell.count for cell in cells_in_file), *sub_shape[1:])
        sub_data = np.empty_like(
            field.value,
            shape=sub_shape,
        )
        for cell in cells_in_file:
            sub_data[cell.offset : cell.offset + cell.count] = field.value[
                cell.index : cell.index + cell.count
            ]

        with h5py.File(
            context.partfile_paths[file_num], "a", libver="latest"
        ) as partfile:
            _save_dataset_part(field, partfile, sub_data=sub_data)

    _create_virtual_dataset_from_cells(
        context.outfile,
        field.output_path,
        context.partfile_paths,
        field.value.shape,
        field.value.dtype,
        structure,
    )


@dataclass
class DatasetSaveStep(SaveStep):
    """Save the dataset to field.output_path

    Note
    ----
    Will use the appropriate field attributes (e.g. `field.chunks`) when creating
    the dataset.
    """

    def __call__(self, context: TranslationContext, next_step: NextStep):
        field = context.field
        if not isinstance(field, DatasetTranslation):
            raise TranslationClassError(step=self, field=field)
        LOGGER.debug(f"Saving dataset {field.output_path}")

        _save_dataset_with_cells(field, context)

        # add source description attribute
        context.outfile[field.output_path].attrs["Source_description"] = (
            field.input_description
        )

        field.value = None
        next_step(context)


@dataclass
class MakeParticleAttributesStep(LoadStep):
    """Load and apply cosmological and unit information"""

    priority: int = SaveStep.priority + 1
    write_out: bool = False
    _: KW_ONLY

    def __call__(self, context: TranslationContext, next_step: NextStep):
        field = context.field
        if not isinstance(field, ParticleDatasetTranslation):
            raise TranslationClassError(step=self, field=field)

        if field.description is None:
            raise TranslationError(f"{field.name} is missing a description!")

        unames = [f"U_{u}" for u in "ILMTt"]

        # we could do something clever here with get/setattr, but this is fine
        field.U_I = 0 if field.U_I is None else field.U_I
        field.U_L = 0 if field.U_L is None else field.U_L
        field.U_M = 0 if field.U_M is None else field.U_M
        field.U_T = 0 if field.U_T is None else field.U_T
        field.U_t = 0 if field.U_t is None else field.U_t
        field.a_scale = 0 if field.a_scale is None else field.a_scale
        field.h_scale = 0 if field.h_scale is None else field.h_scale

        terms = [*unames, "a_scale", "h_scale"]
        a = float(context.quantities.get("a", 1))
        h = float(context.quantities.get("h", 1))
        exponents = {term: float(getattr(field, term)) for term in terms}

        registry = cast(
            UnitRegistry,
            context.quantities.get("registry", UnitRegistry(unit_system="cgs")),
        )

        normalized_coeff = getattr(field, "normalized_coeff", 1)
        conversion_factor_cgs = unyt_quantity(
            normalized_coeff, "dimensionless", registry=registry
        )
        for uname in unames:
            conversion_factor_cgs *= (
                unyt_quantity(1, units=uname, registry=registry) ** exponents[uname]
            )
        conversion_factor_cgs /= unyt_quantity(1, "dimensionless", registry=registry)
        conversion_factor_cgs.convert_to_cgs()

        conversion_factor_physcgs = cast(
            unyt_quantity,
            conversion_factor_cgs
            * a ** exponents["a_scale"]
            * h ** exponents["h_scale"],
        )

        field.conversion_factor_cgs = (
            conversion_factor_cgs.v
            if field.conversion_factor_cgs is None
            else field.conversion_factor_cgs
        )

        field.conversion_factor_physcgs = (
            conversion_factor_physcgs.v
            if field.conversion_factor_physcgs is None
            else field.conversion_factor_physcgs
        )

        names = {"a_scale": "a", "h_scale": "h"}

        unit_str = str(conversion_factor_physcgs.units.get_cgs_equivalent())

        if field.phys_CGS_expression is None:
            field.phys_CGS_expression = " ".join(
                (
                    f"{names.get(term, term)}"
                    f"{'' if exponents[term] == 1.0 else f'^{exponents[term]:g}'}"
                )
                for term in terms
                if exponents[term] != 0.0
            )

            field.phys_CGS_expression += f" [{unit_str}]"

        field.units = unit_str if field.units is None else field.units
        field.units = "" if field.units == "-" else field.units

        field.lossy_compression = (
            "" if field.lossy_compression is None else field.lossy_compression
        )

        attributes = {
            "Units": field.units,
            "Conversion_factor_CGS": field.conversion_factor_cgs,
            "Conversion_factor_PhysCGS": field.conversion_factor_physcgs,
            "Description": field.description,
            "Phys_CGS_expression": field.phys_CGS_expression,
            "Lossy_compression": field.lossy_compression,
            "U_I_exponent": field.U_I,
            "U_L_exponent": field.U_L,
            "U_M_exponent": field.U_M,
            "U_T_exponent": field.U_T,
            "U_t_exponent": field.U_t,
            "a_scale_exponent": field.a_scale,
            "h_scale_exponent": field.h_scale,
        }
        translation = context.translation
        for name, attr in attributes.items():
            translation.add_field(
                translation._default_translation_factory(
                    obj="ConstantAttributeTranslation",
                    path="",
                    input_path="",
                    output_path=f"{field.output_path}.{name}",
                    constant=attr,
                    _explicit=True,
                )
            )

        # context.translation.add_field(
        #     ConstantAttributeTranslation(
        #         output_path=f"{field.output_path}.Units",
        #         constant=expression,
        #         pipeline=TranslationPipeline(),
        #     )
        # )
        next_step(context)


@dataclass
class MoveDatasetAttributesStep(TranslationStep):
    """
    Create translations to move all the dataset attributes
    """

    write_out: bool = False

    def __call__(self, context: TranslationContext, next_step: NextStep):
        field = context.field
        if not isinstance(field, DatasetTranslation):
            raise TranslationClassError(step=self, field=field)
        LOGGER.debug(f"Moving {field.input_path} attributes to {field.output_path}")

        dataset = cast(h5py.Dataset, context.infile[field.input_path])

        translation = context.translation

        def visit_attr(path: str, name: str):
            full_name = f"{path}.{name}"
            mapping = field.name_mapping.get(name)
            if mapping == "[ignore]":
                LOGGER.debug(f"Ignoring {full_name}")
                return
            LOGGER.debug(f"Visiting {full_name}")
            output_path = f"{field.output_path}.{name if mapping is None else mapping}"
            # check if attribute already has explicit translation
            if (
                output_path in translation.out2in
                and translation.out2in[output_path]._explicit
            ):
                LOGGER.debug(f"Skipping already defined field {name}")
                return
            # We only try checking for an already defined output to support
            # single input/multiple output patterns

            if mapping == "[skip]":
                attr_trans = SkipTranslation(
                    input_path=full_name,
                    input_description="",
                    output_path=output_path,
                    pipeline=TranslationPipeline(),
                    _explicit=False,
                )
            else:
                attr_trans = translation._default_translation_factory(
                    obj="attribute",
                    path=full_name,
                    input_path=full_name,
                    output_path=output_path,
                )

            translation.add_field(attr_trans)

        path = dataset.name
        for name in dataset.attrs:
            visit_attr(path=path, name=name)
        next_step(context)
