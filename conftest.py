# Copyright (c) 2026 PoliPhysics Junior Lab, CAMPUS Research Institute, NUST POLITEHNICA Bucharest
# Licensed under the MIT License (see LICENSE file in the repository root).

"""Make the ``ballooning`` package importable when running pytest from this dir."""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
