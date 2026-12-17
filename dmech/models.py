from dataclasses import dataclass
from typing import Tuple


@dataclass
class ModelBase:
    title: str
    view_radius: float
    trail_length: int = 150
    fps: int = 60
    y_top: float = 0.5
    figsize: Tuple[float, float] = (6, 6)


@dataclass
class RodModel(ModelBase):
    rod_lengths: tuple[float, ...] = ()
    gravity: float = 9.81
    bob_colors: tuple[str, ...] = ("#534ab7", "#0f6e56")
    rod_color: str = "#888480"

    @classmethod
    def from_config(cls, config) -> "RodModel":
        lengths = (config.rod_length,) if hasattr(config, "rod_length") else config.rod_lengths
        return cls(
            title=config.title,
            view_radius=config.view_radius,
            y_top=config.view_radius,
            rod_lengths=lengths,
            gravity=config.gravity,
        )


@dataclass
class SpringModel(ModelBase):
    spring_k: float = 40.0
    rest_length: float = 1.0
    gravity: float = 9.81
    bob_colors: tuple[str, ...] = ("#3a86ff", "#ff6b35")
    y_top: float = 0.6
    figsize: Tuple[float, float] = (6, 7)

    @classmethod
    def from_config(cls, config) -> "SpringModel":
        return cls(
            title=f"Spring Double Pendulum via KKT  (k={config.spring_k} N/m, L₀={config.rest_length} m)",
            view_radius=config.view_radius,
            spring_k=config.spring_k,
            rest_length=config.rest_length,
            gravity=config.gravity,
        )


@dataclass
class RackSpec:
    y: float
    length: float
    height: float
    x_index: int


@dataclass
class GearModel(ModelBase):
    gear_centers: tuple[tuple[float, float], ...] = ()
    gear_radii: tuple[float, ...] = ()
    angle_indices: tuple[int, ...] = ()
    gear_colors: tuple[str, ...] = ("#534ab7", "#0f6e56", "#c45c26")
    y_top: float = 1.2
    figsize: Tuple[float, float] = (7, 5)

    @classmethod
    def from_config(cls, config) -> "GearModel":
        return cls(
            title=config.title,
            view_radius=config.view_radius,
            gear_centers=config.gear_centers,
            gear_radii=config.gear_radii,
            angle_indices=config.angle_indices,
        )


@dataclass
class RackPinionModel(ModelBase):
    pinion_center: tuple[float, float] = (0.0, 0.0)
    pinion_radius: float = 0.5
    angle_index: int = 0
    rack: RackSpec | None = None
    pinion_color: str = "#534ab7"
    rack_color: str = "#888480"
    y_top: float = 1.2
    figsize: Tuple[float, float] = (7, 5)

    @classmethod
    def from_config(cls, config) -> "RackPinionModel":
        return cls(
            title=config.title,
            view_radius=config.view_radius,
            pinion_center=config.pinion_center,
            pinion_radius=config.pinion_radius,
            angle_index=config.angle_index,
            rack=config.rack,
        )


@dataclass
class HandModel(ModelBase):
    pinion_center: tuple[float, float] = (0.0, 0.0)
    pinion_radius: float = 0.015
    angle_index: int = 1
    rack_x_index: int = 0
    rack_length: float = 0.11
    rack_height: float = 0.008
    rack_y: float = 0.0
    guide_angle: float = 0.0
    guide_length: float = 0.1
    upper_pin_index: int = 2
    lower_pin_index: int = 4
    upper_pivot: tuple[float, float] = (0.0, 0.0)
    lower_pivot: tuple[float, float] = (0.0, 0.0)
    pivot_to_tip: float = 0.04
    jaw_stem: tuple[tuple[float, float], ...] = ()
    jaw_v: tuple[tuple[float, float], ...] = ()
    workpiece_center: tuple[float, float] = (0.0, 0.0)
    workpiece_radius: float = 0.02
    xlim: tuple[float, float] = (-0.13, 0.18)
    ylim: tuple[float, float] = (-0.105, 0.115)
    figsize: Tuple[float, float] = (8.4, 5.2)

    @classmethod
    def from_config(cls, config) -> "HandModel":
        return cls(
            title=config.title,
            view_radius=config.view_radius,
            pinion_center=config.pinion_center,
            pinion_radius=config.pinion_radius,
            angle_index=config.angle_index,
            rack_x_index=config.rack_x_index,
            rack_length=config.rack_length,
            rack_height=config.rack_height,
            rack_y=config.rack_y,
            guide_angle=config.guide_angle,
            guide_length=config.guide_length,
            upper_pin_index=config.upper_pin_index,
            lower_pin_index=config.lower_pin_index,
            upper_pivot=config.upper_pivot,
            lower_pivot=config.lower_pivot,
            pivot_to_tip=config.pivot_to_tip,
            jaw_stem=config.jaw_stem,
            jaw_v=config.jaw_v,
            workpiece_center=config.workpiece_center,
            workpiece_radius=config.workpiece_radius,
            xlim=config.xlim,
            ylim=config.ylim,
        )
