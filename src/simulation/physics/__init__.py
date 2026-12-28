"""
simulation.physics -- bottom-of-stack flight physics for the cruise-missile sim.

Layers:
    atmosphere.py    : USSA-1976 7-layer atmosphere, Sutherland viscosity,
                       WGS-84 normal gravity & Earth curvature/rotation.
    weather.py       : PBL log-law wind + Ekman veer + 2nd-order MIL-F-8785C
                       Dryden translational/rotational turbulence + discrete gusts.
    aerodynamics.py  : Compressible 3-DoF+ drag polar (Reynolds, Korn/Lock
                       transonic divergence, stall, ground effect, wing deploy,
                       wing-incidence trim AoA, folded-body boost lift/drag).
    booster.py       : Composite-grain solid-rocket motor with thrust-time
                       profile and nozzle ambient-pressure thrust correction.
    engine.py        : Williams F107-class turbofan with Mach/altitude lapse,
                       asymmetric rotor spool lag, pyro-ignition, and TSFC.
    sequencer.py     : Launch rail constraint, BOOST -> CRUISE staging, casing
                       jettison, post-separation wing deployment, and physical
                       boost q*alpha envelope.
    dynamics.py      : High-fidelity 3-DoF rotating-Earth RK4 flight dynamics,
                       2nd-order maneuver dynamics, zero-roll attitude with
                       pitch/FPA alignment, and clean IMU synthesis.

Data flows ONE way: control -> physics -> (new_state, IMU).
Physics never modifies navigation, guidance, or autopilot state.
"""

from missile.controls.control_input import ControlInput
from simulation.physics.dynamics import (
    IMUMeasurement,
    MissileDynamics,
)
from simulation.physics.booster import BoosterSpec, SolidBooster
from simulation.physics.sequencer import FlightSequencer, LaunchMode

__all__ = [
    "MissileDynamics", "ControlInput", "IMUMeasurement",
    "FlightSequencer", "LaunchMode", "SolidBooster", "BoosterSpec",
]
