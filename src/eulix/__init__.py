"""eulix: Euler characteristic curves and surfaces of images, exact or differentiable, for any array library."""

from ._cells import cubical_cells
from ._core import euler_curve, euler_steps, euler_surface

__version__ = "0.1.0"
__all__ = ["cubical_cells", "euler_curve", "euler_steps", "euler_surface"]
