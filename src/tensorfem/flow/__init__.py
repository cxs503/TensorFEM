"""Body-fitted incompressible finite elements and partitioned flow/beam coupling."""

from .airfoil import AirfoilMesh, AirfoilResult, naca00xx_mesh, solve_airfoil
from .cylinder import CylinderChannel, cylinder_channel, cylinder_step, solve_cylinder
from .fsi import Panel, PanelState, PanelStep, advance_panel
from .solver import FlowResult, solve
from .spatial import BoxMesh, PipeMesh, box_mesh, pipe_mesh

__all__ = [
    "AirfoilMesh",
    "AirfoilResult",
    "BoxMesh",
    "CylinderChannel",
    "FlowResult",
    "Panel",
    "PanelState",
    "PanelStep",
    "PipeMesh",
    "advance_panel",
    "box_mesh",
    "cylinder_channel",
    "cylinder_step",
    "naca00xx_mesh",
    "pipe_mesh",
    "solve",
    "solve_airfoil",
    "solve_cylinder",
]
