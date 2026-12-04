#!/usr/bin/env python3
"""Backward-compatible public facade for functional projection helpers.

The implementation is split by responsibility; existing projection scripts can
continue importing this module without changing their CLI or public API.
"""

from projection_common_api import *
from majority_vote_projection import *
from projection_cli import build_parser, run_projection_main
