---
title: Styles
icon: lucide/notepad-text
---

# Styles

## Primary Built-ins

The list of available built-in styles can be obtained from `alchemize-recipes`.
The main style files:

```bash exec="true"
alchemize-recipes
```

## Creating a custom style

Creating a custom style is relatively straightforward, just create a YAML (recommended) or TOML file that depends on a built-in file closest to your snapshot and add or override fields as needed.
For an example, see the `gizmo-dmo` style (reproduced here).

```yaml
--8<-- "src/gusteau_translate/styles/gizmo-pieces/gizmo-dmo.yml"
```

You can use the `alchemize-ls SNAPSHOT_FILE` command to get a listing of all the groups and fields in your snapshot in the GUSTEAU spec format (e.g. `/Header.BoxSize`, `/PartType0/Position`).

## Style-parsing

Styles are parsed with the following functions:

::: gusteau_translate.styles.parse_modular_style_file
    options:
        show_root_heading: true
        heading_level: 3

::: gusteau_translate.styles.parse_style_file
    options:
        show_root_heading: true
        heading_level: 3

## All built-in style files including pieces

Pieces can be composed using the `depends_on` key in the `GUSTEAU` block.
See [parse_modular_style_file](#gusteau_translate.styles.parse_modular_style_file) for more details.

Example:
```yaml
# Style file description

GUSTEAU:
    depends_on: 
      - gizmo-pieces/gizmo-required

# more style file
```

```bash exec="true"
alchemize-recipes -l -1
```

## `alchemize-recipes` CLI

```bash exec="true" source="above" result="ansi"
alchemize-recipes --help
```