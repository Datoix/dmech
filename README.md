# dmech

2D multibody dynamics with holonomic constraints. Bodies and joints are named.
Forces are generalized forces. Constraints are solved each step with a KKT system.
Integration uses SciPy RK45; animation uses Matplotlib.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install jax scipy numpy matplotlib pytest
```

On Windows, activate with `.venv\Scripts\activate`.

## Run examples

```bash
python main.py              # spring double pendulum (default)
python main.py pendulum
python main.py triple
python main.py nbody --n 10
python main.py gear
python main.py gear_train
python main.py rack
python main.py hand         # rack-driven P-(P-O-O) gripper
```

```bash
pytest
```

## Assembly API

Build a system from named bodies, joints, and forces:

```python
from dmech import FixPoint, Gravity2D, Point, Rod, System
from dmech.integrator import integrate_system

pivot = Point("pivot", mass=1.0, xy=(0.0, 0.0))
bob = Point("bob", mass=1.5, xy=(1.0, 0.0))

system = System()
system.add_body(pivot)
system.add_body(bob)
system.add_joint(FixPoint("pin", pivot, (0.0, 0.0)))
system.add_joint(Rod("rod", pivot, bob, length=1.0))
system.add_force(Gravity2D(bob))
system.initialize()

traj = integrate_system(system, t_max=2.0, fps=60)
print(traj.coord("bob", 0)[:5])
print(traj.reaction("pin", frame=0))
```

### Bodies

| Type | DOFs | Use |
| --- | --- | --- |
| `Point(name, mass, xy)` | `x, y` | planar mass |
| `Slider1D(name, mass, x)` | `x` | prismatic coordinate |
| `Rotor(name, inertia, theta)` | `θ` | gear / pinion |

### Joints

| Type | Constraint |
| --- | --- |
| `FixPoint(name, point, xy)` | hold a point fixed |
| `Rod(name, a, b, length)` | fixed distance |
| `SlideOnRay(name, slider, point, angle)` | point on a ray through `(x_slider, 0)` |
| `RackMesh(name, rack, pinion, radius)` | `x − rθ = phase` |
| `GearMesh(name, a, b, r1, r2)` | `r₁θ₁ + r₂θ₂ = phase` |

### Forces

- `Gravity2D(point, g=9.81)`
- `SpringForce(a, b, rest_length, stiffness)`
- `CoordinateSpring(body, coord, rest, stiffness, damping=0)`
- `ConstantForce(body, coord, value)`

Force `evaluate(q, q_dot)` can use velocity (for damping).

### Trajectory

`integrate_system(...)` returns a `Trajectory` with:

- `t`, `q`, `q_dot`, `q_ddot`, `lam`
- `constraint_drift()`
- `coord(body_name, dof=0)`
- `reaction(joint_name, frame=None)` — joint reaction from `Jᵀλ`

Example: plot the upper pivot reaction on the hand:

```python
from dmech.examples import hand
from dmech.integrator import integrate_system

cfg = hand.build()
traj = integrate_system(cfg.system, t_max=3.0, fps=60)
fx = [r["force"][0] for r in traj.reaction("pivot_u_fix")]
```

## Equations

State: coordinates `q`, velocities `q̇`, diagonal mass `M`.

Holonomic constraints `C(q) = 0`. At each step the KKT system is

```
[ M   -Jᵀ ] [ q̈ ]   [ Q ]
[ J    0  ] [ λ  ] = [ -J̇ q̇ - ks C - kd Ċ ]
```

- `J = ∂C/∂q`
- `Q` = generalized applied forces
- `ks`, `kd` = Baumgarte gains (`System(ks=..., kd=...)`)
- Generalized constraint force on the DOFs is `Jᵀλ`

Useful special cases:

- Rigid rod: `|b − a| − L = 0`
- External gear mesh: `r₁θ₁ + r₂θ₂ = φ₀`
- Rack and pinion: `x − rθ = x₀`
- Guide ray at angle α through `(x_r, 0)`: `(x − x_r) sin α − y cos α = 0`

## Layout

```
dmech/
  bodies.py        Point, Slider1D, Rotor
  joints.py        named holonomic joints + reaction()
  forces.py        gravity, springs, ...
  system.py        KKT assembly
  trajectory.py    sampled q, q̇, q̈, λ
  integrator.py    SciPy time stepping
  graphics/        animation views
  examples/        model setups
tests/             pytest suite
main.py            example runner
```
