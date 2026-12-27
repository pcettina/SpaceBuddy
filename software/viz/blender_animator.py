"""SpaceBuddy Swarm — Blender Animation Script
================================================
Run this script INSIDE Blender via:
  Scripting workspace → Open → select this file → Run Script

What it does
------------
1. Reads viz_log.json (schema produced by integration.sim_logging.StateLogger)
2. Creates (or re-uses) one mesh object per drone
3. Inserts location + rotation keyframes for every exported frame
4. Creates a target spacecraft placeholder at the origin
5. Adds orange point lights as thruster plumes (scaled by thrusting state)
6. Sets up a cinematic camera on an orbit path around the scene
7. Configures EEVEE render settings for a space look

Producing viz_log.json
----------------------
Two generators both write the exact same schema, so either works here:

  A. Closed-loop (new, recommended — real PD dynamics):
       python -m swarm_inspection_sim.integration.generate_viz_log \
           --scenario swarm --n-drones 5

  B. Kinematic parametric (original, faster, no controller):
       python -m swarm_inspection_sim.integration.simulation_runner  (legacy)
       or the DemoScenario with mode="kinematic"

Both land at software/viz/viz_log.json by default, which matches the
VIZ_LOG_PATH below. Change the --scenario flag in (A) to pull from any of
the five closed-loop scenarios (single, swarm, moving, allocated).

CONFIGURATION — edit the block below before running
----------------------------------------------------
"""

# ============================================================
# USER CONFIGURATION
# ============================================================

# Absolute path to the JSON log produced by run_demo()
VIZ_LOG_PATH = r"C:\Users\patce\OneDrive\Desktop\Businesses\SpaceBuddy\software\viz\viz_log.json"

# If you have imported a Fusion 360 FBX, set this to the EXACT object name in
# the Blender outliner (e.g. "SpaceBuddy_Drone").  Set to None to use the
# auto-generated cylinder placeholder.
DRONE_MESH_NAME = "Full_Drone v2"

# If you have a spacecraft FBX imported, set its name here.
SPACECRAFT_MESH_NAME = None     # e.g. "Target_Spacecraft"

# Scene scale: 1.0 means 1 Blender unit = 1 metre (recommended)
SCENE_SCALE = 1.0

# Scale factor applied to each drone mesh (adjust if drones are too big/small)
DRONE_SCALE = 0.3

# Render output directory (Blender renders each frame as PNG here)
RENDER_OUTPUT_DIR = r"C:\Users\patce\OneDrive\Desktop\Businesses\SpaceBuddy\software\viz\frames"

# Target frame-rate (must match export_fps used in run_demo)
FPS = 24

# Drone body colour (RGBA linear)
DRONE_COLOR = (0.8, 0.85, 0.9, 1.0)     # near-white metallic

# Thruster plume colour and energy when firing
PLUME_COLOR = (1.0, 0.45, 0.05, 1.0)    # orange
PLUME_ENERGY_ON = 80.0
PLUME_ENERGY_OFF = 0.0

# Camera orbit radius (metres from origin)
CAMERA_RADIUS = 25.0
CAMERA_HEIGHT = 10.0
CAMERA_ORBIT_PERIOD_FRAMES = 600        # full orbit over N frames

# ============================================================
# SCRIPT — no edits needed below this line
# ============================================================

import json
import math
import sys
from pathlib import Path

try:
    import bpy
    import mathutils
except ImportError:
    print("ERROR: This script must be run inside Blender (bpy not available).")
    sys.exit(1)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def load_log(path: str) -> dict:
    with open(path, "r") as fh:
        return json.load(fh)


def clear_animation_data(obj) -> None:
    if obj.animation_data:
        obj.animation_data_clear()


def new_material(name: str, color: tuple, emission_strength: float = 0.0):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Metallic"].default_value = 0.8
    bsdf.inputs["Roughness"].default_value = 0.2
    if emission_strength > 0:
        bsdf.inputs["Emission Color"].default_value = color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    out = nodes.new("ShaderNodeOutputMaterial")
    mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_drone_mesh(name: str) -> bpy.types.Object:
    """Create a simple capsule-shaped drone placeholder."""
    # Body cylinder
    bpy.ops.mesh.primitive_cylinder_add(
        radius=0.25, depth=0.6, location=(0, 0, 0)
    )
    body = bpy.context.active_object
    body.name = name
    mat = new_material(f"Mat_{name}", DRONE_COLOR)
    body.data.materials.append(mat)

    # Four arm stubs (simplified — just scale body for a quick visual)
    bpy.ops.mesh.primitive_cube_add(size=0.08, location=(0, 0, 0))
    arm = bpy.context.active_object
    arm.scale = (1.5, 0.12, 0.06)
    arm.name = f"{name}_arm_H"
    arm.parent = body
    arm.data.materials.append(mat)

    bpy.ops.mesh.primitive_cube_add(size=0.08, location=(0, 0, 0))
    arm2 = bpy.context.active_object
    arm2.scale = (0.12, 1.5, 0.06)
    arm2.name = f"{name}_arm_V"
    arm2.parent = body
    arm2.data.materials.append(mat)

    return body


def make_spacecraft_mesh() -> bpy.types.Object:
    """Create a simple box spacecraft placeholder."""
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0, 0, 0))
    obj = bpy.context.active_object
    obj.name = "Target_Spacecraft"
    obj.scale = (2.0, 0.8, 0.8)
    bpy.ops.object.transform_apply(scale=True)
    mat = new_material("Mat_Spacecraft", (0.6, 0.6, 0.65, 1.0))
    obj.data.materials.append(mat)

    # Solar panel representation
    for side in (+1, -1):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, side * 2.2, 0))
        panel = bpy.context.active_object
        panel.scale = (1.8, 0.8, 0.05)
        bpy.ops.object.transform_apply(scale=True)
        panel.name = f"SolarPanel_{'+' if side > 0 else '-'}"
        panel.parent = obj
        panel_mat = new_material(
            f"Mat_Panel_{side}", (0.05, 0.1, 0.4, 1.0), emission_strength=0.5
        )
        panel.data.materials.append(panel_mat)
    return obj


def add_thruster_light(parent_obj, name: str) -> bpy.types.Object:
    """Add an orange point light parented to the drone for thruster glow."""
    light_data = bpy.data.lights.new(name=f"Light_{name}", type="POINT")
    light_data.color = PLUME_COLOR[:3]
    light_data.energy = PLUME_ENERGY_OFF
    light_obj = bpy.data.objects.new(f"Light_{name}", light_data)
    bpy.context.collection.objects.link(light_obj)
    light_obj.location = (0.0, 0.0, -0.4)   # below drone body
    light_obj.parent = parent_obj
    return light_obj


def setup_camera(total_frames: int) -> bpy.types.Object:
    """Create a camera that orbits the origin."""
    cam_data = bpy.data.cameras.new("OrbitCamera")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("OrbitCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    # Add Track To constraint pointing at origin
    empty = bpy.data.objects.new("CameraTarget", None)
    empty.location = (0, 0, 0)
    bpy.context.collection.objects.link(empty)

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = empty
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    # Keyframe camera orbit
    r = CAMERA_RADIUS
    h = CAMERA_HEIGHT
    period = CAMERA_ORBIT_PERIOD_FRAMES

    for f in range(0, total_frames + period, period // 12):
        angle = (f / period) * 2.0 * math.pi
        cam_obj.location = (
            r * math.cos(angle),
            r * math.sin(angle),
            h,
        )
        cam_obj.keyframe_insert(data_path="location", frame=f)

    # Smooth interpolation
    if cam_obj.animation_data and cam_obj.animation_data.action:
        try:
            for fcurve in cam_obj.animation_data.action.fcurves:
                for kp in fcurve.keyframe_points:
                    kp.interpolation = "BEZIER"
        except AttributeError:
            pass

    return cam_obj


def setup_lighting() -> None:
    """Set up a dark space environment with a distant sun (star)."""
    # Remove default light if present
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT" and obj.name == "Light":
            bpy.data.objects.remove(obj, do_unlink=True)

    # Distant sun (simulating star)
    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = 3.0
    sun_data.color = (1.0, 0.98, 0.92)
    sun_obj = bpy.data.objects.new("Sun", sun_data)
    sun_obj.rotation_euler = (math.radians(30), math.radians(-45), 0)
    bpy.context.collection.objects.link(sun_obj)

    # Dark space background
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.0, 0.0, 0.005, 1.0)
        bg.inputs["Strength"].default_value = 0.05


def configure_eevee(total_frames: int) -> None:
    """Set EEVEE render settings for a space look."""
    scene = bpy.context.scene
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE"
    scene.render.fps = FPS
    scene.frame_start = 0
    scene.frame_end = total_frames - 1
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = RENDER_OUTPUT_DIR

    # Bloom + AO — attribute names vary across Blender versions
    eevee = scene.eevee
    try:
        eevee.use_bloom = True
        eevee.bloom_threshold = 0.8
        eevee.bloom_intensity = 0.5
        eevee.bloom_radius = 4.0
    except AttributeError:
        pass  # Blender 4.2+ handles bloom differently

    try:
        eevee.use_gtao = True
        eevee.gtao_distance = 0.2
    except AttributeError:
        pass

    print(f"[SpaceBuddy] Render configured: {scene.render.resolution_x}×"
          f"{scene.render.resolution_y}  {FPS} fps  frames 0–{total_frames - 1}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> None:
    log_path = Path(VIZ_LOG_PATH)
    if not log_path.exists():
        print(f"[SpaceBuddy] ERROR: viz_log.json not found at {log_path}")
        print("  Run:  python -m integration.simulation_runner  (from swarm_inspection_sim/)")
        return

    print(f"[SpaceBuddy] Loading {log_path} ...")
    data = load_log(str(log_path))
    meta = data["meta"]
    frames = data["frames"]
    n_drones = meta["n_drones"]
    total_frames = meta["total_frames"]

    print(f"[SpaceBuddy] {n_drones} drones  {total_frames} frames  "
          f"{meta['duration_s']:.1f} s  {meta['fps']} fps")

    # Scene setup
    setup_lighting()
    configure_eevee(total_frames)

    # Target spacecraft
    if SPACECRAFT_MESH_NAME and SPACECRAFT_MESH_NAME in bpy.data.objects:
        spacecraft = bpy.data.objects[SPACECRAFT_MESH_NAME]
        spacecraft.location = (0, 0, 0)
        print(f"[SpaceBuddy] Using imported spacecraft: {SPACECRAFT_MESH_NAME}")
    else:
        spacecraft = make_spacecraft_mesh()
        print("[SpaceBuddy] Created placeholder spacecraft (replace with Fusion FBX import)")

    # Drone objects and their plume lights
    drone_objs = []
    plume_lights = []

    for i in range(n_drones):
        name = f"Drone_{i:02d}"

        if DRONE_MESH_NAME and DRONE_MESH_NAME in bpy.data.objects:
            src = bpy.data.objects[DRONE_MESH_NAME]

            # Duplicate the source and all its children (full hierarchy)
            def duplicate_hierarchy(source, new_parent=None):
                obj_copy = source.copy()
                if source.data:
                    obj_copy.data = source.data.copy()
                bpy.context.collection.objects.link(obj_copy)
                if new_parent:
                    obj_copy.parent = new_parent
                for child in source.children:
                    duplicate_hierarchy(child, obj_copy)
                return obj_copy

            drone_obj = duplicate_hierarchy(src)
            drone_obj.name = name
            drone_obj.scale = (DRONE_SCALE, DRONE_SCALE, DRONE_SCALE)
            print(f"[SpaceBuddy] Duplicated {DRONE_MESH_NAME} → {name}")
        else:
            drone_obj = make_drone_mesh(name)

        clear_animation_data(drone_obj)
        drone_obj.rotation_mode = "QUATERNION"
        drone_objs.append(drone_obj)

        light = add_thruster_light(drone_obj, name)
        plume_lights.append(light)

    # Hide the original source object so it doesn't sit in the scene
    if DRONE_MESH_NAME and DRONE_MESH_NAME in bpy.data.objects:
        src_obj = bpy.data.objects[DRONE_MESH_NAME]
        src_obj.hide_set(True)
        src_obj.hide_render = True
        for child in src_obj.children_recursive:
            child.hide_set(True)
            child.hide_render = True
        print(f"[SpaceBuddy] Hidden original {DRONE_MESH_NAME}")

    print(f"[SpaceBuddy] Inserting keyframes for {total_frames} frames ...")

    # Keyframe loop
    for frame_data in frames:
        f = frame_data["frame"]
        for d in frame_data["drones"]:
            i = d["id"]
            obj = drone_objs[i]
            light = plume_lights[i]

            # Position (scale by SCENE_SCALE)
            x, y, z = [v * SCENE_SCALE for v in d["pos"]]
            obj.location = (x, y, z)
            obj.keyframe_insert(data_path="location", frame=f)

            # Orientation (quaternion w, x, y, z)
            qw, qx, qy, qz = d["quat"]
            obj.rotation_quaternion = mathutils.Quaternion((qw, qx, qy, qz))
            obj.keyframe_insert(data_path="rotation_quaternion", frame=f)

            # Thruster plume intensity
            energy = PLUME_ENERGY_ON if d["thrusting"] else PLUME_ENERGY_OFF
            light.data.energy = energy
            light.data.keyframe_insert(data_path="energy", frame=f)

    # Set all keyframe interpolation to LINEAR for physics accuracy
    def set_linear(action):
        try:
            for fcurve in action.fcurves:
                for kp in fcurve.keyframe_points:
                    kp.interpolation = "LINEAR"
        except AttributeError:
            pass

    for obj in drone_objs:
        if obj.animation_data and obj.animation_data.action:
            set_linear(obj.animation_data.action)

    for light in plume_lights:
        # Light energy keyframes live on light.data, not the object
        if light.data.animation_data and light.data.animation_data.action:
            set_linear(light.data.animation_data.action)

    # Camera
    setup_camera(total_frames)

    # Jump to frame 0
    bpy.context.scene.frame_set(0)

    print("[SpaceBuddy] Animation ready.")
    print("  Press SPACE in the viewport to preview.")
    print("  Render → Render Animation (Ctrl+F12) to export frames.")
    print(f"  Frames will save to: {RENDER_OUTPUT_DIR}")


main()
