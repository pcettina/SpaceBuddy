# SpaceBuddy Arch Angel — XIAO ESP32-S3 demo firmware

A self-contained Arduino sketch that runs the **same closed-loop attitude
controller as the Python simulation** on a 3D-printed working model. Tilt
the model, and the four gimbals visibly slew to "fight" the tilt. Press the
BOOT button to capture an arbitrary commanded reference attitude.

## Hardware

| Part | Notes |
|---|---|
| Seeed Studio XIAO ESP32-S3 | The brain. Any ESP32 with PWM works in a pinch. |
| Adafruit BNO055 9-DOF IMU | I²C, on-chip sensor fusion produces a hardware quaternion |
| 8× micro servos (HS-40 / SG90) | Pitch + yaw per gimbal × 4 gimbals |
| Optional: 4× WS2812 LEDs | Thruster plume visualization (set `SB_USE_LEDS = 1`) |
| 1S LiPo or USB power | The XIAO regulates 5V from VBUS |

### Wiring

```
BNO055   ↔  XIAO ESP32-S3
  VIN    →  3V3
  GND    →  GND
  SDA    →  D4 (GPIO5)
  SCL    →  D5 (GPIO6)

Servo i (pitch_pin, yaw_pin)  ←  values from gimbal_config.h
  GPIO 0 → gimbal 0 pitch
  GPIO 1 → gimbal 0 yaw
  GPIO 2 → gimbal 1 pitch
  GPIO 3 → gimbal 1 yaw
  ... (8 servos total)
  Servo V+ → 5V rail (NOT the XIAO 3V3)
  Servo GND → common ground
```

The auto-generated `gimbal_config.h` carries the canonical pin assignments
in `SB_GIMBALS[].pitch_pin` / `.yaw_pin`. Edit `drone_config.yaml` and rerun
the export script to change them.

## Build

1. Install **Arduino IDE 2.x** with the **ESP32 board package** (board:
   *XIAO_ESP32S3*).
2. Install these libraries from Library Manager:
   - Adafruit BNO055
   - Adafruit Unified Sensor
   - ESP32Servo
   - Adafruit NeoPixel (optional, only if `SB_USE_LEDS = 1`)
3. Open `spacebuddy_demo.ino`. The sketch picks up `gimbal_config.h` and the
   three `sb_*.h` headers automatically because they live in the sketch
   folder.
4. Select port → upload. Open Serial Monitor at 115200 baud to see telemetry.

## Lockstep with the simulation

Every numeric constant in this firmware lives in `gimbal_config.h`, which is
**auto-generated** by the Python sim from the single source of truth at
`software/swarm_inspection_sim/config/drone_config.yaml`. Tweak a controller
gain or a gimbal pin in the YAML, then run:

```bash
cd software
python -m swarm_inspection_sim.integration.hardware_export \
    --out-root ../hardware/firmware_artifacts
cp ../hardware/firmware_artifacts/firmware/gimbal_config.h \
   ../hardware/firmware/spacebuddy_demo/gimbal_config.h
```

The header now matches the YAML, the firmware uses the new values on next
upload, and the Python simulation uses the same values automatically.

## How the math stays in lockstep

The three sketch-local headers each have a Python counterpart they mirror:

| C++ header | Python module | What it does |
|---|---|---|
| `sb_quaternion.h` | `gnc/control/attitude_controller.py` | Hamilton product, conjugate, body-frame error quaternion |
| `sb_attitude_pd.h` | `gnc/control/attitude_controller.py` | `tau = kp * q_err.vec - kd * (omega - omega_ref)` |
| `sb_gimbal_map.h` | (no direct equivalent — physical-only) | Maps body torque to per-gimbal pitch/yaw deflections for the 4-gimbal tetrahedral layout |

If you change one, change the other. The Python tests in
`software/swarm_inspection_sim/tests/test_target_centering.py` are the
authoritative behavior contract — port any new logic over.

## Troubleshooting

- **BNO055 not detected.** Check the I²C address (0x28 vs 0x29 — set by the
  ADR pad on the breakout) and that pull-ups exist (the Adafruit board has
  them onboard, generic clones may not).
- **Servos jitter or hum.** Power them from the 5V rail, not the XIAO's
  3V3. Use a separate BEC if servo current draw resets the MCU.
- **Drift over time.** The BNO055's hardware fusion drifts a few degrees per
  hour without magnetometer calibration. Press the BOOT button to recapture
  the reference.
- **Gimbals slew the wrong way.** The torque-to-gimbal sign convention in
  `sb_gimbal_map.h` assumes the standard SpaceBuddy body frame (X forward,
  Y right, Z up). Flip a sign in `kPitchGain` / `kYawGain` if your physical
  servo orientation is mirrored.

## Demo script (for the Langley meeting)

1. Power the model. Wait for "Arch Angel demo booting..." on serial.
2. Hold the model flat, press BOOT to capture level reference.
3. Tilt the model 30° in pitch — the front and rear gimbals slew to fight it.
4. Tilt 30° in roll — the side gimbals respond.
5. Spin it about Z (yaw) — all 4 gimbals deflect in the same yaw direction.
6. Open the Python simulation side-by-side and show the same numbers in the
   serial telemetry as in the sim. **Same code, different hardware.**
