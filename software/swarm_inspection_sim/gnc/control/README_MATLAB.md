# SpaceBuddy MATLAB closed-loop port

A MATLAB implementation of the SpaceBuddy closed-loop GNC stack, line-for-line
parallel to the Python sim under `software/swarm_inspection_sim/gnc/` and
`software/swarm_inspection_sim/sim/`. Use this as a hands-on sandbox for
tweaking gains, experimenting with new control laws, or running quick
parametric sweeps in a MATLAB-native environment.

## Setup

1. Open MATLAB (R2020a or newer — tested against R2023b features).
2. Add the repo's MATLAB sources to the path. From MATLAB:
   ```matlab
   addpath(genpath('C:\Users\patce\OneDrive\Desktop\Businesses\SpaceBuddy\software\swarm_inspection_sim'))
   ```
3. (Optional) Save the path so you don't have to re-add it every session:
   `pathtool` → Save.

## Run the demo

From the MATLAB command window:

```matlab
result = demo_target_centering();
```

This runs a 30 s single-drone rendezvous:
- 9.96 kg drone starts at `(8, 5, 3)` with a 90° roll about body X
- Target at origin, 3 m standoff sphere
- PD position + quaternion attitude controllers with saturation
- Live matplotlib-style plots (3D trajectory + error convergence)
- Prints final position and attitude errors

Expected output (should match the Python sim to within ~0.1 mm):

```
[demo_target_centering] Final position error: 0.0091 m
[demo_target_centering] Final attitude error: 0.0001 deg
```

### Tuning

All gains are exposed as Name-Value arguments:

```matlab
% Make it snappy
result = demo_target_centering('pos_kp', 1.2, 'att_kp', 1.2);

% Loosen saturation and watch the drone overshoot
result = demo_target_centering('force_max_N', 8, 'torque_max_Nm', 0.5);

% Different initial conditions
result = demo_target_centering('initial_pos', [15; -8; 4]);
```

The `result` struct returns every time history (position, quaternion,
velocity, angular velocity, error norms) so you can slice and plot in your
own scripts.

## File map

```
software/swarm_inspection_sim/
├── gnc/
│   ├── control/
│   │   ├── quat_mult.m            Hamilton product (scalar-first)
│   │   ├── quat_conjugate.m       Conjugate / inverse for unit quaternions
│   │   ├── quat_error_body.m      BODY-FRAME shortest-arc error quaternion
│   │   ├── quat_pd_torque.m       Attitude PD producing body torque
│   │   ├── position_pd_force.m    Translational PD producing world force
│   │   ├── lqr_controller.m       (pre-existing) LQR reference design
│   │   └── thruster_allocator.m   (pre-existing) quadprog allocation
│   └── guidance/
│       ├── look_at_quaternion.m   LOS -> attitude quaternion
│       └── ring_slot.m            Drone i on a ring around a target
├── sim/
│   └── physics/
│       ├── state_derivatives.m    dy/dt for RigidBody6DOF state
│       └── rigid_body_step.m      Classical RK4 integrator
└── integration/
    └── demo_target_centering.m    Top-level closed-loop demo script
```

## Parity with the Python sim

Every function here has a direct Python counterpart. If you tweak one, tweak
the other. The authoritative behavior contract is the Python test suite
under `software/swarm_inspection_sim/tests/` — in particular
`test_closed_loop_body_frame_regression` locks down the body-frame error
convention we use in both implementations.

| MATLAB | Python |
|---|---|
| `quat_mult.m` | `sim/physics/rigid_body_dynamics.py::_quat_mult` |
| `quat_error_body.m` | `gnc/control/attitude_controller.py::quat_error` |
| `quat_pd_torque.m` | `gnc/control/attitude_controller.py::QuaternionPDController.compute_torque` |
| `position_pd_force.m` | `gnc/control/position_controller.py::PositionPDController.compute_force` |
| `look_at_quaternion.m` | `gnc/guidance/target_centering.py::look_at_quaternion` |
| `ring_slot.m` | `gnc/guidance/target_centering.py::ring_slot` |
| `state_derivatives.m` | `sim/physics/rigid_body_dynamics.py::_state_derivatives` |
| `rigid_body_step.m` | `sim/physics/rigid_body_dynamics.py::_step_rk4` |
| `demo_target_centering.m` | `integration/demo_target_centering.py::run_single_drone` |

## Things to try (hands-on exercises)

1. **Tune the controller for your dt.** Start with `dt = 0.1` and watch the
   saturated PD get unstable. Drop `dt` until it's smooth again. This is
   exactly the stability boundary discussion on real flight hardware.

2. **Port the swarm ring formation.** `ring_slot.m` returns one slot at a
   time — wrap it in a small script that loops over `n_slots` drones and
   see how the ring assembles. Compare to `run_swarm_ring` in Python.

3. **Plug in the existing LQR.** Both `lqr_controller.m` and
   `quat_pd_torque.m` live side by side. Swap one for the other in the
   demo and see which converges faster for the same gains. Note the LQR
   needs a precomputed `K` matrix (you can derive it from `lqr()` against
   a linearized 6-DOF system if you want to do the math).

4. **Hook up the real thruster allocator.** `thruster_allocator.m` already
   takes a wrench and returns per-thruster commands. Add a call after
   `quat_pd_torque` in the demo, print the result, and see when the
   quadprog output saturates. Matches Scenario E in the Python sim
   (~83% saturation at default gains).

5. **Compare apples to apples.** Run the Python sim with the same
   parameters and overlay the two `pos_err` curves. They should be
   indistinguishable — if not, something drifted and the parity tests
   will tell you where.

## Caveats

- `demo_target_centering.m` uses `inputParser` which is R2007a+ — should
  work on basically any modern MATLAB.
- `look_at_quaternion.m` uses Shepperd's rotation-matrix-to-quaternion
  branch, same as the Python version, to avoid singularities.
- The RK4 integrator uses `inv(I)` instead of `I\rhs` for symmetry with
  the Python code. If you want faster LU-based solves, change the one
  line in `rigid_body_step.m`.
- Plots use MATLAB's native styling (grid off, box off). Change the
  `plot_result` subfunction in `demo_target_centering.m` if you want a
  different style.
