project = "carmel"
copyright = "2026, carmel contributors"
author = "carmel contributors"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "myst_nb",
]

# tutorials/pbmc3k.ipynb (linked into docs/tutorials) is shown with the outputs it was saved with
nb_execution_mode = "off"

templates_path = ["_templates"]
exclude_patterns = ["_build", "superpowers"]

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_logo = "_static/logo.svg"

# Napoleon settings
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True

# Autodoc settings
autodoc_member_order = "bysource"
autodoc_undoc_members = True
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}

# carmel.ml needs the ml extra; document it without installing torch
autodoc_mock_imports = ["torch", "safetensors"]
