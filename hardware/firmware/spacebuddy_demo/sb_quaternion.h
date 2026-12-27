// SpaceBuddy quaternion math, mirrors the Python sim convention exactly.
//
// Scalar-first quaternions [w, x, y, z]. Hamilton product convention. The
// body-frame error quaternion is q_current* * q_desired (NOT the world-frame
// q_desired * q_current*) so its vector part can be fed directly into a
// body-frame torque controller without any change of basis. This must stay
// in lockstep with software/swarm_inspection_sim/gnc/control/attitude_controller.py.

#ifndef SB_QUATERNION_H
#define SB_QUATERNION_H

#include <math.h>

struct Vec3 {
    float x;
    float y;
    float z;
};

struct Quat {
    float w;
    float x;
    float y;
    float z;
};

static inline Quat sb_quat_identity() {
    return Quat{1.0f, 0.0f, 0.0f, 0.0f};
}

static inline Quat sb_quat_conjugate(const Quat& q) {
    return Quat{q.w, -q.x, -q.y, -q.z};
}

static inline Quat sb_quat_normalize(const Quat& q) {
    const float n = sqrtf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (n < 1e-9f) return sb_quat_identity();
    return Quat{q.w / n, q.x / n, q.y / n, q.z / n};
}

// Hamilton product q1 * q2.
static inline Quat sb_quat_mult(const Quat& a, const Quat& b) {
    Quat r;
    r.w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    r.x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
    r.y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
    r.z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
    return r;
}

// Body-frame shortest-arc error quaternion: q_current* * q_desired.
// Vector part is the rotation axis (in body coordinates) that takes the
// current body orientation to the desired one. Negate if the scalar part
// is negative so the controller always rotates the short way around.
static inline Quat sb_quat_error(const Quat& q_current, const Quat& q_desired) {
    Quat e = sb_quat_mult(sb_quat_conjugate(q_current), q_desired);
    if (e.w < 0.0f) {
        e.w = -e.w;
        e.x = -e.x;
        e.y = -e.y;
        e.z = -e.z;
    }
    return e;
}

#endif  // SB_QUATERNION_H
