"""Bundle the existing client templates and sample skills into built wheels."""

from pathlib import Path
from runpy import run_path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithStarter(build_py):
    def run(self):
        super().run()
        root = Path(__file__).resolve().parent
        source_assets = run_path(str(root / "skillfoundry" / "starter.py"))["source_assets"]
        for name, source in source_assets(root):
            target = Path(self.build_lib) / "skillfoundry" / "_starter_assets" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            self.copy_file(str(source), str(target))


setup(cmdclass={"build_py": BuildWithStarter})
