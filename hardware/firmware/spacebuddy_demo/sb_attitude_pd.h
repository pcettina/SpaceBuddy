// SpaceBuddy quaternion PD attitude controller, mirrors the Python sim.
//
//   tau_body = kp * q_err.vec - kd * (omega_body - omega_ref)
//
// Where q_err is the body-frame shortest-arc error quaternion. This is the
// exact form used by software/swarm_inspection_sim/gnc/control/attitude_controller.py
// — keep it that way so sim and hardware behaviour match.

#ifndef SB_ATTITUDE_PD_H
#define SB_ATTITUDE_PD_H

#include "sb_quaternion.h"

struct AttitudePDGains {
    float kp;
    float kd;
    float torque_max;  // per-axis saturation; 0 disables
};

static inline float sb_clipf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

// Compute body-frame torque command from current and desired attitude.
// omega_body is the current body-frame angular velocity (rad/s).
// omega_ref is the desired body-frame angular velocity (usually zero).
static inline Vec3 sb_attitude_pd(
    const Quat& q_current,
    const Quat& q_desired,
    const Vec3& omega_body,
    const Vec3& omega_ref,
    const AttitudePDGains& gains
) {
    const Quat e = sb_quat_error(q_current, q_desired);
    Vec3 tau;
    tau.x = gains.kp * e.x - gains.kd * (omega_body.x - omega_ref.x);
    tau.y = gains.kp * e.y - gains.kd * (omega_body.y - omega_ref.y);
    tau.z = gains.kp * e.z - gains.kd * (omega_body.z - omega_ref.z);

    if (gains.torque_max > 0.0f) {
        tau.x = sb_clipf(tau.x, -gains.torque_max, gains.torque_max);
        tau.y = sb_clipf(tau.y, -gains.torque_max, gains.torque_max);
        tau.z = sb_clipf(tau.z, -gains.torque_max, gains.torque_max);
    }
    return tau;
}

#endif  // SB_ATTITUDE_PD_H
