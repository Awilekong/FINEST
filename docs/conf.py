"""Public FINEST documentation; does not import simulation or policy modules."""
from pathlib import Path

project = "FINEST"
author = "FINEST contributors"
copyright = "2026, FINEST contributors"
release = (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()
language = "en"
root_doc = "index"
source_suffix = {".md": "markdown"}
extensions = ["myst_parser"]
myst_enable_extensions = ["colon_fence"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "pics/**", "development/**", "Thumbs.db", ".DS_Store"]
nitpicky = True
show_warning_types = True
html_theme = "alabaster"
html_title = "FINEST Documentation"
html_show_sourcelink = False
html_show_sphinx = False
html_use_index = False
