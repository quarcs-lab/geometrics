"""Startup of the docs kernel (``make kernel`` registers it as ``geometrics-docs``).

Every page of the website runs in this kernel, so every figure and table on the site
uses geometrics' dark navy theme, through the public API a reader would call. It also
keeps the data loaders' download log (which names the local cache path) off the pages.
"""

import logging

import geometrics as gm

gm.set_theme("dark")
logging.getLogger("pooch").setLevel(logging.WARNING)
