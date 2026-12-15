"""Export version-matched SkillFoundry assets without editing client settings."""

from importlib.resources import files
from pathlib import Path


def source_assets(root: Path) -> list[tuple[str, Path]]:
    """Map the canonical release source files to paths inside the starter bundle."""
    front_door = root / "plugin" / "skills" / "skillfoundry" / "SKILL.md"
    configs = sorted(p for p in (root / "plugin" / "configs").glob("*") if p.suffix in {".json", ".toml"})
    samples = sorted((root / "examples" / "skills").glob("*/SKILL.md"))
    if not front_door.is_file() or not configs or not samples:
        raise FileNotFoundError("Incomplete SkillFoundry starter assets")
    return [
        ("SKILL.md", front_door),
        *((f"configs/{p.name}", p) for p in configs),
        *((f"examples/{p.parent.name}/SKILL.md", p) for p in samples),
    ]


def export_starter(destination: Path) -> list[str]:
    """Write only to a new directory; do not load skills or change any config."""
    bundle = files("skillfoundry").joinpath("_starter_assets")
    if bundle.is_dir():
        content = [("SKILL.md", bundle.joinpath("SKILL.md").read_bytes())]
        content.extend((f"configs/{p.name}", p.read_bytes()) for p in bundle.joinpath("configs").iterdir() if p.is_file())
        content.extend(
            (f"examples/{p.name}/SKILL.md", p.joinpath("SKILL.md").read_bytes())
            for p in bundle.joinpath("examples").iterdir() if p.is_dir()
        )
    else:
        # An editable installation uses the canonical checkout paths.
        root = Path(__file__).resolve().parent.parent
        content = [(name, src.read_bytes()) for name, src in source_assets(root)]
    destination.mkdir()
    for name, data in sorted(content):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(data)
    return sorted(name for name, _ in content)
