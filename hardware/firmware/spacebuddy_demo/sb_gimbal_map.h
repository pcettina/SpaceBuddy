// SpaceBuddy gimbal mapping: body torque -> per-gimbal pitch/yaw angles.
//
// The Arch Angel demonstrator has 4 tetrahedrally placed gimballed thrusters
// (positions auto-generated in gimbal_config.h). This file maps a desired
// 3-axis body torque into per-gimbal pitch and yaw deflections so the demo
// gimbals visually slew to the right pose for any controller command.
//
// Convention
// ----------
//   - pitch deflects the engine "up/down" relative to the gimbal's local
//     tangential axis (rotation about radial × axial)
//   - yaw deflects the engine "left/right" relative to the same tangential
//     axis (rotation about local axial)
//
// For a physical model with no actual thruster output, the only purpose is
// visual: the gimbals should noticeably slew when the IMU senses a tilt that
// the controller is trying to correct. The mapping below is geometrically
// motivated but not a true bound-constrained least-squares allocation; that
// would require either a precomputed pseudoinverse table or scipy on the MCU.
//
// Each gimbal projects the desired torque vector onto its local frame:
//   - pitch ∝ torque component perpendicular to its position direction
//   - yaw   ∝ z component of torque (shared yaw authority across all 4)
//
// The Python sim's full B matrix would give a more accurate mapping, but for
// a demo this looks correct in real time and runs in microseconds on the XIAO.

#ifndef SB_GIMBAL_MAP_H
#define SB_GIMBAL_MAP_H

#include "sb_quaternion.h"

struct GimbalAngles {
    float pitch_rad;
    float yaw_rad;
};

// Map a body-frame torque to one gimbal's local pitch/yaw deflection.
//   tau_body : 3-axis body torque (N·m)
//   azimuth_rad : gimbal azimuth on the bus (radians, 0 = +X)
//   gain_pitch : torque-to-pitch scale [rad / (N·m)]
//   gain_yaw   : torque-to-yaw   scale [rad / (N·m)]
//   max_rad   : per-axis mechanical limit
static inline GimbalAngles sb_torque_to_gimbal(
    const Vec3& tau_body,
    float azimuth_rad,
    float gain_pitch,
    float gain_yaw,
    float max_rad
) {
    // Local tangential = (-sin(az), cos(az), 0); the torque "tilt" we want
    // each gimbal to express is the projection of tau onto the tangential
    // plane perpendicular to the gimbal's radial direction.
    const float cos_a = cosf(azimuth_rad);
    const float sin_a = sinf(azimuth_rad);

    // tangential component of tau in the body XY plane
    const float tau_tangential = -sin_a * tau_body.x + cos_a * tau_body.y;

    GimbalAngles g;
    g.pitch_rad = gain_pitch * tau_tangential;
    g.yaw_rad   = gain_yaw   * tau_body.z;

    if (g.pitch_rad >  max_rad) g.pitch_rad =  max_rad;
    if (g.pitch_rad < -max_rad) g.pitch_rad = -max_rad;
    if (g.yaw_rad   >  max_rad) g.yaw_rad   =  max_rad;
    if (g.yaw_rad   < -max_rad) g.yaw_rad   = -max_rad;
    return g;
}

#endif  // SB_GIMBAL_MAP_H
