import math
from dataclasses import dataclass

from dmech import (
    CoordinateSpring,
    Distance,
    Entity,
    Fixed,
    PointOnLine,
    RackPinion,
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

    rack = Entity(mass=[0.2])
    pinion = Entity(mass=[5e-5])
    pin_u = Entity(mass=[pin_mass, pin_mass])
    pin_l = Entity(mass=[pin_mass, pin_mass])
    pivot_u = Entity(mass=[0.5, 0.5])
    pivot_l = Entity(mass=[0.5, 0.5])

    rack[0] = 0.0
    pinion[0] = 0.0
    pin_u[0], pin_u[1] = pose.pin
    pin_l[0], pin_l[1] = pose.pin[0], -pose.pin[1]
    pivot_u[0], pivot_u[1] = pose.pivot
    pivot_l[0], pivot_l[1] = pose.pivot[0], -pose.pivot[1]

    system = System()
    for entity in (rack, pinion, pin_u, pin_l, pivot_u, pivot_l):
        system.add_entity(entity)

    # Pinion sits above the rack, so +x rolls clockwise.
    mesh = RackPinion(-pinion_radius)
    mesh.connect(rack, pinion)
    system.add_constraint(mesh)

    upper_guide = PointOnLine(pose.alpha)
    upper_guide.connect(rack, pin_u)
    system.add_constraint(upper_guide)

    lower_guide = PointOnLine(-pose.alpha)
    lower_guide.connect(rack, pin_l)
    system.add_constraint(lower_guide)

    upper_finger = Distance(pose.pivot_to_tip)
    upper_finger.link(pin_u, pivot_u)
    system.add_constraint(upper_finger)

    lower_finger = Distance(pose.pivot_to_tip)
    lower_finger.link(pin_l, pivot_l)
    system.add_constraint(lower_finger)

    upper_pivot = Fixed([pose.pivot[0], pose.pivot[1]])
    upper_pivot.fix(pivot_u)
    system.add_constraint(upper_pivot)

    lower_pivot = Fixed([pose.pivot[0], -pose.pivot[1]])
    lower_pivot.fix(pivot_l)
    system.add_constraint(lower_pivot)

    # Rest is part-way open, so the closed CAD pose springs open and back.
    system.add_force(CoordinateSpring(rack, 0, rest=0.012, stiffness=5.0))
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
    solution, t_eval = integrate_system(config.system, fps=model.fps, t_max=6.0)
    print("Calculation complete! Playing animation...")
    Animator(t_eval, HandView(model, solution, config.system)).run()
