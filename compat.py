"""
ui/compat.py
--------------
Streamlit's widget sizing API has shifted across versions:
    - Older Streamlit: only `use_container_width=True/False`
    - Newer Streamlit (~1.4x+): `use_container_width` is deprecated in
      favor of `width="stretch"` / `width="content"`, and is scheduled
      for eventual removal.

These wrappers always try the modern `width=` syntax first (so no
deprecation warnings print on current Streamlit), then fall back to
`use_container_width`, then to a bare call - so the app runs cleanly
on old and new Streamlit installs without the person needing to match
an exact pinned version.
"""

import streamlit as st


def _stretch_kwargs(use_container_width: bool) -> dict:
    return {"width": "stretch" if use_container_width else "content"}


def safe_image(*args, use_container_width: bool = True, **kwargs):
    """st.image() wrapper: tries width=, falls back to use_container_width, then bare."""
    try:
        return st.image(*args, **_stretch_kwargs(use_container_width), **kwargs)
    except TypeError:
        try:
            return st.image(*args, use_container_width=use_container_width, **kwargs)
        except TypeError:
            return st.image(*args, **kwargs)


def safe_button(*args, use_container_width: bool = True, **kwargs):
    """st.button() wrapper: tries width=, falls back to use_container_width, then bare."""
    try:
        return st.button(*args, **_stretch_kwargs(use_container_width), **kwargs)
    except TypeError:
        try:
            return st.button(*args, use_container_width=use_container_width, **kwargs)
        except TypeError:
            return st.button(*args, **kwargs)


def safe_download_button(*args, use_container_width: bool = True, **kwargs):
    """st.download_button() wrapper: tries width=, falls back to use_container_width, then bare."""
    try:
        return st.download_button(*args, **_stretch_kwargs(use_container_width), **kwargs)
    except TypeError:
        try:
            return st.download_button(*args, use_container_width=use_container_width, **kwargs)
        except TypeError:
            return st.download_button(*args, **kwargs)


def safe_dataframe(*args, use_container_width: bool = True, **kwargs):
    """st.dataframe() wrapper: tries width=, falls back to use_container_width/hide_index, then bare."""
    try:
        return st.dataframe(*args, **_stretch_kwargs(use_container_width), **kwargs)
    except TypeError:
        try:
            return st.dataframe(*args, use_container_width=use_container_width, **kwargs)
        except TypeError:
            kwargs.pop("hide_index", None)
            return st.dataframe(*args, **kwargs)
