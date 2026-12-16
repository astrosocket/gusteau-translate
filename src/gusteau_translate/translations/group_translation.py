import logging
from dataclasses import KW_ONLY, dataclass
from pathlib import Path
from typing import cast

import h5py

from ..base_steps.base import LoadStep, SaveStep, SkipStep
from ..config import LOGGER_NAME
from ..pipeline import NextStep
from ..translation_base import (
    FieldTranslation,
    TranslationClassError,
    TranslationContext,
    TranslationError,
    TranslationStep,
)

LOGGER = logging.getLogger(LOGGER_NAME)


@dataclass
class GroupTranslation(FieldTranslation):
    _: KW_ONLY
    has_particles: bool = False
    """Flag denoting whether any datasets under this group are particle datasets"""
    description: str | None = None
    """Description of the fields contained in this group.
    Must be provided if has_particles is True
    """
    tags: list[str] | None = None
    """
    List of tags on this group. Must be provided (but can be empty) if 
    has_particles is True. All tags listed here must always be satisfied.
    See Also: possible_tags
    """
    possible_tags: list[str] | None = None
    """
    List of potential tags on this group. Tags in this list may not be valid
    depending on presence/absence of children and will be removed from the final
    list if so. 
    """

    def __post_init__(self):
        self.pipeline.append(GroupSaveStep())
        self.pipeline.append(GroupLoadStep())
        if self.input_path:
            self.pipeline.append(ProcessGroupChildrenStep())
        if self.has_particles and (self.description is None or self.tags is None):
            raise TranslationError(
                f"Particle Group {self.name} must specify"
                " the `description` and `tags` fields!"
            )
        self.pipeline.append(CheckParticlesStep())
        self.pipeline.append(AddPossibleTags())

    @property
    def name(self) -> str:
        return Path(self.output_path).stem


@dataclass
class CreateGroupTranslation(GroupTranslation):
    """Create a missing group (skips GroupLoadStep)"""

    def __post_init__(self):
        self.input_path = ""
        super().__post_init__()
        self.pipeline.remove("GroupLoadStep")


@dataclass
class GroupLoadStep(LoadStep):
    """'Load' the group at field.input_path"""

    def __call__(self, context: TranslationContext, next_step: NextStep):
        field = cast(GroupTranslation, context.field)
        if field.input_path not in context.infile:
            if field._required:
                raise TranslationError(
                    f"Required group {field.input_path} not present!"
                )
            LOGGER.debug(
                f"Optional group {field.input_path} not present. Nothing to translate"
            )
            return
        LOGGER.debug(f"Loading group {field.input_path}")
        next_step(context)


@dataclass
class CheckParticlesStep(SkipStep):
    """Skip remaining pipeline if particle group and no particles"""

    def __call__(self, context: TranslationContext, next_step: NextStep):
        field = context.field
        if not isinstance(field, GroupTranslation):
            raise TranslationClassError(step=self, field=field)

        if field.has_particles:
            particle_group = field.output_path.removeprefix("/").split("/")[0]
            p_idx = -1
            for i, name in enumerate(context.quantities["Particle_names"]):
                if name == particle_group:
                    p_idx = i
            particle_number = (
                context.quantities["Particle_numbers"][p_idx] if p_idx >= 0 else -1
            )
            if particle_number <= 0:
                super().__call__(context, next_step)
                return

        next_step(context)


@dataclass
class AddPossibleTags(TranslationStep):
    """Add possible tags to the map of tags to be checked later"""

    def __call__(self, context: TranslationContext, next_step: NextStep):
        field = context.field
        if not isinstance(field, GroupTranslation):
            raise TranslationClassError(step=self, field=field)

        if field.possible_tags:
            context.quantities.setdefault("possible_tags", []).append(field)

        next_step(context)


def _save_group(outfile: h5py.File, field: GroupTranslation):
    # using require group instead of create group since it might already
    # exist
    group = outfile.require_group(field.output_path)  # add source description attribute
    group.attrs["Source_description"] = field.input_description
    if field.description is not None:
        group.attrs["Description"] = field.description
    if field.tags is not None:
        group.attrs["Tags"] = field.tags


@dataclass
class GroupSaveStep(SaveStep):
    """Create the group at field.output_path"""

    def __call__(self, context: TranslationContext, next_step: NextStep):
        field = cast(GroupTranslation, context.field)
        LOGGER.debug(f"Saving group {field.output_path}")

        _save_group(context.outfile, field)

        if context.options.num_partfiles > 1:
            # only do this if we actually have more than one output file
            for partfile_path in context.partfile_paths:
                with h5py.File(partfile_path, "a") as outfile:
                    _save_group(outfile, field)

        next_step(context)


@dataclass
class ProcessGroupChildrenStep(TranslationStep):
    """Recursively process children to update paths"""

    priority: int = SaveStep.priority + 50
    write_out: bool = False

    def __call__(self, context: TranslationContext, next_step: NextStep):
        field = context.field
        if not isinstance(field, GroupTranslation):
            raise TranslationClassError(step=self, field=field)
        LOGGER.debug(
            f"Processing children of {field.input_path} --> {field.output_path}"
        )

        group = cast(h5py.Group, context.infile[field.input_path])

        translation = context.translation

        def visit_object(
            name: str, out_name: str, obj: h5py.Group | h5py.Dataset | str
        ):
            LOGGER.debug(f"Visiting {name}")
            child_fields = translation.get_fields_from_input(name)
            child_field = translation.get_field_from_output(out_name)
            child_fields.extend([] if child_field is None else [child_field])
            if child_fields:
                LOGGER.debug(f"Skipping already defined field {name}")
                return
            obj = (
                "particles"
                if isinstance(obj, h5py.Dataset) and field.has_particles
                else obj
            )
            subfield = translation._default_translation_factory(
                obj, name, out_replace=(field.input_path, field.output_path)
            )
            subfield._explicit = False
            if isinstance(subfield, GroupTranslation):
                subfield.has_particles = field.has_particles
            # LOGGER.debug(
            #     f"Adding translation {subfield.input_path} to {subfield.output_path}"
            # )
            translation.add_field(subfield)

        def update_translations(_: str, obj: h5py.Group | h5py.Dataset) -> None:
            name = str(obj.name)
            out_name = name.replace(field.input_path, field.output_path)
            visit_object(name, out_name, obj)
            if isinstance(obj, h5py.Dataset):
                # datasets handle their own attributes
                return
            for attr in obj.attrs:
                visit_object(f"{name}.{attr}", f"{out_name}.{attr}", "")
            return

        group.visititems(func=update_translations)
        for attr in group.attrs:
            visit_object(f"{group.name}.{attr}", f"{field.output_path}.{attr}", "")

        next_step(context)
