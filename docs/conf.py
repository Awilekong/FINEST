"""Public FINEST documentation; does not import simulation or policy modules."""
import os
from pathlib import Path

project = "FINEST"
author = "FINEST contributors"
copyright = "2026, FINEST contributors"
release = (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()
language = "en"
root_doc = "index"
source_suffix = {".md": "markdown"}
extensions = ["myst_parser", "sphinx_copybutton", "sphinx.ext.githubpages"]
myst_enable_extensions = ["colon_fence"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "pics/**", "development/**", "Thumbs.db", ".DS_Store"]
nitpicky = True
show_warning_types = True
html_theme = "furo"
html_title = "FINEST"
html_short_title = "FINEST"
html_static_path = ["_static"]
html_css_files = ["finest.css"]
html_favicon = "_static/finest-mark.svg"
html_logo = "_static/finest-mark.svg"
html_show_sourcelink = False
html_show_sphinx = False
html_use_index = False
html_copy_source = False
html_baseurl = os.environ.get("FINEST_DOCS_BASE_URL", "https://awilekong.github.io/FINEST/")
repository = os.environ.get("GITHUB_REPOSITORY", "Awilekong/FINEST")
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#087f8c",
        "color-brand-content": "#086e7a",
        "color-sidebar-background": "#f5f8fa",
        "font-stack": 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
        "font-stack--monospace": '"SFMono-Regular", Consolas, "Liberation Mono", monospace',
    },
    "dark_css_variables": {
        "color-brand-primary": "#6ed8ca",
        "color-brand-content": "#6ed8ca",
        "color-sidebar-background": "#101b28",
        "color-background-primary": "#14202e",
        "color-background-secondary": "#1b2a3b",
        "color-foreground-primary": "#e5edf4",
        "color-foreground-secondary": "#b3c4d3",
    },
    "source_repository": f"https://github.com/{repository}/",
    "source_branch": "main",
    "source_directory": "docs/",
    "top_of_page_buttons": ["view", "edit"],
}
copybutton_copy_empty_lines = False
copybutton_remove_prompts = True
copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True
