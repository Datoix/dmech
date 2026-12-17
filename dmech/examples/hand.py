import math
from dataclasses import dataclass

from dmech import (
    CoordinateSpring,
    FixPoint,
    Point,
    RackMesh,
    Rod,
    Rotor,
    SlideOnRay,
    Slider1D,
    System,
)
from dmech import models
from dmech.graphics import Animator, HandView
from dmech.integrator import integrate_system
from dmech.models import (
    HandDriveSpec,
    HandFrameSpec,
    HandGuideSpec,
    HandJawSpec,
    HandPinSpec,
    HandPivotSpec,
    HandWorkpieceSpec,
)


@dataclass(frozen=True)
class CadPose:
    """Closed pose taken from the CAD sketch, in metres."""

    alpha: float
    pin: tuple[float, float]
    pivot: tuple[float, float]
    pivot_to_tip: float
    jaw_stem: tuple[tuple[float, float], tuple[float, float]]
    jaw_v: tuple[tuple[float, float], ...]
    workpiece_center: tuple[float, float]
    workpiece_radius: float
    guide_length: float


def cad_closed_pose() -> CadPose:
    mm = 1e-3
    diag = 47 * mm
    pin_y = 40 * mm
    half = 40 * mm
    drop = 5.5 * mm
    face = 25 * mm

    x_pin = math.sqrt(diag * diag - pin_y * pin_y)
    alpha = math.atan2(pin_y, x_pin)
    # Apex sits `drop` below the finger; 25 mm edges are the tangent V faces.
    reach = pin_y - drop
    beta = math.acos(face / reach)
    dx = face * math.sin(beta)
    dy = face * math.cos(beta)
    apex = (half, -drop)

    return CadPose(
        alpha=alpha,
        pin=(x_pin, pin_y),
        pivot=(x_pin + half, pin_y),
        pivot_to_tip=half,
        jaw_stem=((half, 0.0), apex),
        jaw_v=((half - dx, -drop - dy), apex, (half + dx, -drop - dy)),
        workpiece_center=(x_pin + 2 * half, 0.0),
        workpiece_radius=reach * math.sin(beta),
        guide_length=100 * mm,
    )


@dataclass
class HandConfig:
    system: System
    drive: HandDriveSpec
    guides: HandGuideSpec
    pins: HandPinSpec
    pivots: HandPivotSpec
    jaw: HandJawSpec
    workpiece: HandWorkpieceSpec
    frame: HandFrameSpec
    view_radius: float
    title: str = "P-(P-O-O) Gripper"


def build() -> HandConfig:
    pose = cad_closed_pose()
    pinion_radius = 0.015
    rack_length = 0.11
    pin_mass = 0.03

    rack = Slider1D("rack", mass=0.2)
    pinion = Rotor("pinion", inertia=5e-5)
    pin_u = Point("pin_u", mass=pin_mass, xy=pose.pin)
    pin_l = Point("pin_l", mass=pin_mass, xy=(pose.pin[0], -pose.pin[1]))
    pivot_u = Point("pivot_u", mass=0.5, xy=pose.pivot)
    pivot_l = Point("pivot_l", mass=0.5, xy=(pose.pivot[0], -pose.pivot[1]))

    system = System()
    for body in (rack, pinion, pin_u, pin_l, pivot_u, pivot_l):
        system.add_body(body)

    # Pinion sits above the rack, so +x rolls clockwise.
    system.add_joint(RackMesh("drive", rack, pinion, -pinion_radius))
    system.add_joint(SlideOnRay("guide_u", rack, pin_u, pose.alpha))
    system.add_joint(SlideOnRay("guide_l", rack, pin_l, -pose.alpha))
    system.add_joint(Rod("finger_u", pin_u, pivot_u, pose.pivot_to_tip))
    system.add_joint(Rod("finger_l", pin_l, pivot_l, pose.pivot_to_tip))
    system.add_joint(FixPoint("pivot_u_fix", pivot_u, pose.pivot))
    system.add_joint(FixPoint("pivot_l_fix", pivot_l, (pose.pivot[0], -pose.pivot[1])))

    # Rest is part-way open, so the closed CAD pose springs open and back.
    system.add_force(CoordinateSpring(rack, 0, rest=0.012, stiffness=5.0, name="open_spring"))
    system.initialize()

    return HandConfig(
        system=system,
        drive=HandDriveSpec(
            pinion_center=(-rack_length / 2, pinion_radius),
            pinion_radius=pinion_radius,
            angle_index=pinion.index,
            rack_x_index=rack.index,
            rack_length=rack_length,
            rack_height=0.008,
            rack_y=0.0,
        ),
        guides=HandGuideSpec(angle=pose.alpha, length=pose.guide_length),
        pins=HandPinSpec(upper_index=pin_u.index, lower_index=pin_l.index),
        pivots=HandPivotSpec(
            upper=pose.pivot,
            lower=(pose.pivot[0], -pose.pivot[1]),
        ),
        jaw=HandJawSpec(
            pivot_to_tip=pose.pivot_to_tip,
            stem=pose.jaw_stem,
            v_face=pose.jaw_v,
        ),
        workpiece=HandWorkpieceSpec(
            center=pose.workpiece_center,
            radius=pose.workpiece_radius,
        ),
        frame=HandFrameSpec(xlim=(-0.13, 0.18), ylim=(-0.105, 0.115)),
        view_radius=0.18,
    )


def run(_args=None):
    config = build()
    model = models.HandModel.from_config(config)
    traj = integrate_system(config.system, fps=model.fps, t_max=6.0)
    print("Calculation complete! Playing animation...")
    Animator(traj.t, HandView(model, traj, config.system)).run()
