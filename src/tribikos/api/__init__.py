"""FastAPI HTTP & telemetry service layer (Milestone 3 ownership).

This subpackage owns the local REST API bridging the React/Vite Parametric
Engineering Workbench (``web/``) to the Python reference oracle
(``tribikos.physics``) and the compiled Mojo AVX2 shared library
(``tribikos_kernels.so``), including live engine selection, measured
``solve_time_ms`` reporting, scenario presets, and 2D tradespace sweep routes.
"""

from __future__ import annotations
