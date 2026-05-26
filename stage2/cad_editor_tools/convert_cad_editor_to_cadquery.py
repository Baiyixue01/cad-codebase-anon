#!/usr/bin/env python3
"""Backward-compatible entrypoint for old to-cadquery converter name."""

from __future__ import annotations

import sys
from convert_cad_editor_cadquery_bridge import main


if __name__ == "__main__":
    sys.argv[0] = "convert_cad_editor_to_cadquery.py"
    main()
