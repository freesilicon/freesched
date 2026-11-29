# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Module entry point for python -m freesched_bench."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
