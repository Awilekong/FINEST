"""Sphinx configuration for the public InsertJoco documentation site."""

from __future__ import annotations


project = "InsertJoco"
author = "InsertJoco contributors"
copyright = "2026, InsertJoco contributors"
language = "en"

root_doc = "index"
source_suffix = {".md": "markdown"}
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "development/**",
    "pics/**",
    # Pre-site engineering notes remain available in the repository but are
    # not part of the English public documentation tree.
    "adding_rl_task.md",
    "custom_policy_integration.md",
    "grasp_then_insert_demonstrations.md",
    "il_product_workflow.md",
    "mjlab_gpu_migration.md",
    "multi_task_rl_architecture.md",
    "rl_relative_pose_contract_v2.md",
    "single_arm_insert_act.md",
    "single_arm_insert_controller_diagnostics_20260705.md",
    "single_arm_insert_hydra_wandb.md",
    "single_arm_insert_rl_implementation_review.md",
    "specialized_insert_tasks.md",
    "xwg_lmy_migration_audit.md",
]

extensions = [
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxext.opengraph",
    "sphinx_sitemap",
    "sphinx.ext.githubpages",
]

myst_enable_extensions = [
    "attrs_block",
    "attrs_inline",
    "colon_fence",
    "deflist",
]
myst_heading_anchors = 3

nitpicky = True
show_warning_types = True

html_theme = "sphinx_book_theme"
html_title = "InsertJoco Documentation"
html_logo = "_static/brand/insertjoco-logo.svg"
html_favicon = "_static/brand/insertjoco-mark.svg"
html_static_path = ["_static"]
html_css_files = ["styles/insertjoco.css"]
html_extra_path = ["robots.txt"]
html_baseurl = "https://awilekong.github.io/InsertJoco/docs/"
html_show_sourcelink = False
html_show_sphinx = False
html_use_index = False

html_theme_options = {
    "repository_url": "https://github.com/Awilekong/InsertJoco",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_fullscreen_button": True,
    "home_page_in_toc": True,
    "show_navbar_depth": 2,
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

ogp_site_url = html_baseurl
ogp_site_name = project
ogp_image = "_static/brand/insertjoco-social-card.png"
ogp_image_alt = "InsertJoco — contact-rich insertion, built to be reproducible"
ogp_description_length = 180
ogp_type = "website"
ogp_custom_meta_tags = (
    '<meta property="og:image:width" content="1200" />',
    '<meta property="og:image:height" content="630" />',
    '<meta name="twitter:card" content="summary_large_image" />',
)

sitemap_url_scheme = "{link}"

# The repository is private during site staging, so GitHub returns 404 to the
# unauthenticated linkcheck builder. Internal documentation links still build
# strictly; remove these two ignores when the repository is made public.
linkcheck_ignore = [
    r"^https://github\.com/Awilekong/InsertJoco/?$",
    r"^https://github\.com/Awilekong/InsertJoco/issues/?$",
]
