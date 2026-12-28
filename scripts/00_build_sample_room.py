#!/usr/bin/env python3
"""
Builds a richly textured synthetic room model + Gazebo Harmonic SDF world
(worlds/sample_room.sdf) so the complete video -> 3DGS -> Gazebo pipeline
can be tested immediately without needing a phone video first.

Also exports a clean single-mesh reference (models/sample_room/room_ref.obj + PNG textures)
so simulated camera flythroughs match the Gazebo room exactly.
"""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "sample_room"
TEX_DIR = MODEL_DIR / "textures"
WORLD_PATH = ROOT / "worlds" / "sample_room.sdf"


def _noise(h: int, w: int, scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, scale, (h, w, 1)).astype(np.float32)


def make_textures() -> dict[str, Path]:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Wood parquet floor (rich plank seams + grain for SfM keypoints)
    w, h = 512, 512
    img = np.zeros((h, w, 3), dtype=np.float32)
    plank_h = 32
    rng = np.random.default_rng(1)
    for row in range(h // plank_h):
        y0, y1 = row * plank_h, (row + 1) * plank_h
        offset = (row % 2) * 64
        for col in range(-1, w // 128 + 2):
            x0 = max(0, col * 128 + offset)
            x1 = min(w, (col + 1) * 128 + offset)
            if x1 <= x0:
                continue
            tone = rng.uniform(0.75, 1.15)
            base = np.array([156, 112, 72], dtype=np.float32) * tone
            patch = np.tile(base, (y1 - y0, x1 - x0, 1))
            # Wood grain stripes
            yy = np.linspace(0, 6 * np.pi, y1 - y0)[:, None, None]
            grain = 10.0 * np.sin(yy + rng.uniform(0, 3.14))
            img[y0:y1, x0:x1] = patch + grain
            img[y0 : y0 + 2, x0:x1] = [65, 42, 24]
            img[y0:y1, x0 : min(x0 + 2, w)] = [65, 42, 24]
    img = np.clip(img + _noise(h, w, 4.0, 2), 0, 255).astype(np.uint8)
    p = TEX_DIR / "floor_wood.png"
    Image.fromarray(img).save(p)
    paths["floor"] = p

    # 2. Area rug (geometric Moroccan/diamond pattern — awesome SfM features!)
    im = Image.new("RGB", (512, 512), (218, 206, 186))
    d = ImageDraw.Draw(im)
    d.rectangle([14, 14, 498, 498], outline=(42, 74, 108), width=16)
    d.rectangle([38, 38, 474, 474], outline=(178, 86, 56), width=8)
    for gy in range(80, 440, 80):
        for gx in range(80, 440, 80):
            pts = [(gx, gy - 30), (gx + 30, gy), (gx, gy + 30), (gx - 30, gy)]
            d.polygon(pts, fill=(42, 74, 108), outline=(178, 86, 56), width=3)
            d.ellipse([gx - 10, gy - 10, gx + 10, gy + 10], fill=(228, 178, 82))
    arr = np.clip(np.asarray(im, np.float32) + _noise(512, 512, 6.0, 3), 0, 255).astype(np.uint8)
    p = TEX_DIR / "rug.png"
    Image.fromarray(arr).save(p)
    paths["rug"] = p

    # 3. Wall plaster + wainscoting trim + subtle texture
    def make_wall(name: str, base_rgb, seed: int) -> Path:
        arr = np.ones((512, 512, 3), dtype=np.float32) * np.array(base_rgb, dtype=np.float32)
        yy, xx = np.mgrid[0:512, 0:512]
        # Subtle plaster variation
        wave = 6.0 * np.sin(xx / 23.0) * np.cos(yy / 29.0) + 4.0 * np.sin((xx + yy) / 17.0)
        arr += wave[:, :, None] + _noise(512, 512, 5.5, seed)
        # Wainscoting lower panels
        arr[360:, :] *= 0.88
        arr[354:366, :] = [235, 232, 224]
        for px in range(16, 496, 96):
            arr[376:484, px : px + 4] = [215, 210, 200]
            arr[376:484, px + 76 : px + 80] = [215, 210, 200]
            arr[376:380, px : px + 80] = [215, 210, 200]
            arr[480:484, px : px + 80] = [215, 210, 200]
        # Baseboard
        arr[492:, :] = [238, 235, 228]
        arr[488:492, :] = [140, 134, 126]
        out = TEX_DIR / f"{name}.png"
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(out)
        return out

    paths["wall_north"] = make_wall("wall_north", [222, 214, 202], 10)
    paths["wall_south"] = make_wall("wall_south", [204, 215, 220], 11)
    paths["wall_east"] = make_wall("wall_east", [218, 208, 198], 12)
    paths["wall_west"] = make_wall("wall_west", [208, 218, 208], 13)

    # 4. Framed Posters (high-contrast artwork gives rock-solid COLMAP tracking)
    def make_poster(name: str, style: int) -> Path:
        im = Image.new("RGB", (384, 288), (242, 238, 228))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 383, 287], outline=(48, 36, 26), width=18)
        if style == 0:
            # Mountain sunset poster
            d.rectangle([20, 20, 364, 268], fill=(38, 62, 104))
            d.ellipse([140, 48, 244, 152], fill=(238, 132, 62))
            d.polygon([(20, 268), (110, 118), (210, 268)], fill=(62, 48, 82))
            d.polygon([(140, 268), (255, 102), (364, 268)], fill=(44, 34, 62))
            d.polygon([(60, 268), (175, 156), (295, 268)], fill=(96, 68, 92))
            for k in range(6):
                d.line([(20, 210 + k * 10), (364, 210 + k * 10)], fill=(230, 190, 110), width=2)
        elif style == 1:
            # Bauhaus geometric grid
            colors = [(206, 56, 48), (38, 86, 156), (236, 184, 44), (36, 36, 36), (72, 148, 118)]
            d.rectangle([20, 20, 364, 268], fill=(246, 242, 232))
            d.ellipse([40, 40, 180, 180], fill=colors[0])
            d.rectangle([196, 36, 346, 140], fill=colors[1])
            d.polygon([(40, 250), (140, 160), (220, 250)], fill=colors[2])
            d.rectangle([210, 160, 346, 250], fill=colors[4])
            d.ellipse([240, 174, 316, 236], fill=colors[3])
            d.line([(188, 20), (188, 268)], fill=(30, 30, 30), width=6)
            d.line([(20, 150), (364, 150)], fill=(30, 30, 30), width=6)
        else:
            # Window sky view with panes
            d.rectangle([20, 20, 364, 268], fill=(120, 186, 236))
            d.ellipse([260, 38, 326, 104], fill=(252, 242, 178))
            d.ellipse([54, 72, 156, 118], fill=(244, 248, 252))
            d.ellipse([110, 56, 198, 108], fill=(248, 250, 254))
            d.rectangle([20, 196, 364, 268], fill=(82, 148, 76))
            for bx in range(44, 340, 52):
                d.rectangle([bx, 150, bx + 32, 210], fill=(168, 146, 128))
            d.line([(192, 20), (192, 268)], fill=(245, 245, 242), width=14)
            d.line([(20, 144), (364, 144)], fill=(245, 245, 242), width=14)
        out = TEX_DIR / f"{name}.png"
        im.save(out)
        return out

    paths["poster_mountain"] = make_poster("poster_mountain", 0)
    paths["poster_bauhaus"] = make_poster("poster_bauhaus", 1)
    paths["window_view"] = make_poster("window_view", 2)

    # 5. Bookshelf front (colorful spines)
    im = Image.new("RGB", (256, 384), (92, 58, 36))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(77)
    palette = [
        (178, 52, 48), (48, 92, 152), (56, 134, 88), (218, 168, 48),
        (128, 74, 142), (206, 112, 48), (64, 146, 158), (222, 216, 198),
    ]
    for shelf in range(4):
        y0 = 16 + shelf * 92
        y1 = y0 + 76
        d.rectangle([14, y0, 242, y1], fill=(52, 34, 22))
        x = 18
        while x < 224:
            bw = int(rng.integers(10, 22))
            bh = int(rng.integers(50, 72))
            col = palette[int(rng.integers(0, len(palette)))]
            d.rectangle([x, y1 - bh, min(x + bw, 238), y1], fill=col, outline=(28, 20, 14))
            d.line([(x + 2, y1 - bh + 10), (min(x + bw - 2, 236), y1 - bh + 10)], fill=(238, 232, 214), width=2)
            x += bw + 2
    p = TEX_DIR / "bookshelf_front.png"
    im.save(p)
    paths["bookshelf"] = p

    # 6. Ceiling tiles
    arr = np.ones((512, 512, 3), dtype=np.float32) * np.array([232, 230, 225], dtype=np.float32)
    arr += _noise(512, 512, 4.0, 99)
    for k in range(0, 512, 128):
        arr[k : k + 3, :] = [196, 192, 185]
        arr[:, k : k + 3] = [196, 192, 185]
    p = TEX_DIR / "ceiling.png"
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(p)
    paths["ceiling"] = p

    return paths


def _box_sdf(name: str, pose: str, size: str, rgba: str | None = None, texture_file: str | None = None) -> str:
    if texture_file:
        material = f"""
          <material>
            <ambient>0.85 0.85 0.85 1</ambient>
            <diffuse>0.95 0.95 0.95 1</diffuse>
            <specular>0.08 0.08 0.08 1</specular>
            <pbr>
              <metal>
                <albedo_map>textures/{texture_file}</albedo_map>
                <roughness>0.85</roughness>
                <metalness>0.0</metalness>
              </metal>
            </pbr>
          </material>"""
    else:
        material = f"""
          <material>
            <ambient>{rgba}</ambient>
            <diffuse>{rgba}</diffuse>
            <specular>0.12 0.12 0.12 1</specular>
          </material>"""

    return f"""
      <link name="{name}">
        <pose>{pose}</pose>
        <collision name="{name}_col">
          <geometry><box><size>{size}</size></box></geometry>
        </collision>
        <visual name="{name}_vis">
          <geometry><box><size>{size}</size></box></geometry>{material}
        </visual>
      </link>"""


def write_gazebo_room(textures: dict[str, Path]) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # Room dimensions: X in [-3.0, 3.0] (6m), Y in [-2.5, 2.5] (5m), Z in [0.0, 3.0] (3m)
    links = [
        # Floor & rug & ceiling
        _box_sdf("floor", "0 0 -0.05 0 0 0", "6.2 5.2 0.1", texture_file="floor_wood.png"),
        _box_sdf("rug", "0.2 -0.1 0.005 0 0 0", "2.6 1.8 0.01", texture_file="rug.png"),
        _box_sdf("ceiling", "0 0 3.05 0 0 0", "6.2 5.2 0.1", texture_file="ceiling.png"),
        # 4 Walls
        _box_sdf("wall_north", "0 2.55 1.5 0 0 0", "6.2 0.1 3.0", texture_file="wall_north.png"),
        _box_sdf("wall_south", "0 -2.55 1.5 0 0 0", "6.2 0.1 3.0", texture_file="wall_south.png"),
        _box_sdf("wall_east", "3.05 0 1.5 0 0 0", "0.1 5.2 3.0", texture_file="wall_east.png"),
        _box_sdf("wall_west", "-3.05 0 1.5 0 0 0", "0.1 5.2 3.0", texture_file="wall_west.png"),
        # Wall art / window
        _box_sdf("poster_north", "0.0 2.48 1.65 0 0 0", "1.4 0.03 1.0", texture_file="poster_mountain.png"),
        _box_sdf("poster_south", "-0.6 -2.48 1.6 0 0 0", "1.2 0.03 0.9", texture_file="poster_bauhaus.png"),
        _box_sdf("window_east", "2.98 0.0 1.65 0 0 0", "0.03 1.4 1.0", texture_file="window_view.png"),
        _box_sdf("poster_west", "-2.98 -0.4 1.65 0 0 0", "0.03 1.2 0.9", texture_file="poster_bauhaus.png"),
        # Wooden desk on north wall
        _box_sdf("desk_top", "1.65 1.95 0.74 0 0 0", "1.4 0.72 0.05", rgba="0.52 0.34 0.20 1"),
        _box_sdf("desk_leg1", "1.02 1.65 0.36 0 0 0", "0.06 0.06 0.72", rgba="0.22 0.22 0.24 1"),
        _box_sdf("desk_leg2", "2.28 1.65 0.36 0 0 0", "0.06 0.06 0.72", rgba="0.22 0.22 0.24 1"),
        _box_sdf("desk_leg3", "1.02 2.25 0.36 0 0 0", "0.06 0.06 0.72", rgba="0.22 0.22 0.24 1"),
        _box_sdf("desk_leg4", "2.28 2.25 0.36 0 0 0", "0.06 0.06 0.72", rgba="0.22 0.22 0.24 1"),
        # Monitor on desk
        _box_sdf("monitor_stand", "1.65 2.08 0.80 0 0 0", "0.18 0.14 0.08", rgba="0.16 0.16 0.18 1"),
        _box_sdf("monitor_screen", "1.65 2.08 1.06 0 0 0", "0.62 0.04 0.36", rgba="0.10 0.24 0.42 1"),
        # Desk chair
        _box_sdf("chair_seat", "1.65 1.32 0.45 0 0 0", "0.48 0.46 0.06", rgba="0.22 0.38 0.48 1"),
        _box_sdf("chair_back", "1.65 1.11 0.74 0 0 0", "0.48 0.06 0.52", rgba="0.22 0.38 0.48 1"),
        _box_sdf("chair_base", "1.65 1.32 0.22 0 0 0", "0.08 0.08 0.42", rgba="0.18 0.18 0.20 1"),
        # Bookshelf on west wall
        _box_sdf("bookshelf_body", "-2.68 1.10 0.95 0 0 0", "0.42 1.10 1.90", rgba="0.34 0.21 0.13 1"),
        _box_sdf("bookshelf_books", "-2.45 1.10 0.95 0 0 0", "0.04 1.02 1.78", texture_file="bookshelf_front.png"),
        # Sofa on south-west side
        _box_sdf("sofa_base", "-0.6 -1.65 0.22 0 0 0", "1.9 0.82 0.44", rgba="0.46 0.26 0.22 1"),
        _box_sdf("sofa_back", "-0.6 -2.02 0.58 0 0 0", "1.9 0.18 0.54", rgba="0.42 0.22 0.19 1"),
        _box_sdf("sofa_arm_l", "-1.46 -1.65 0.42 0 0 0", "0.18 0.82 0.36", rgba="0.40 0.22 0.18 1"),
        _box_sdf("sofa_arm_r", "0.26 -1.65 0.42 0 0 0", "0.18 0.82 0.36", rgba="0.40 0.22 0.18 1"),
        _box_sdf("pillow_1", "-1.12 -1.80 0.56 0 0 0.2", "0.34 0.16 0.32", rgba="0.86 0.68 0.24 1"),
        _box_sdf("pillow_2", "0.00 -1.80 0.56 0 0 -0.2", "0.34 0.16 0.32", rgba="0.28 0.54 0.62 1"),
        # Coffee table on rug
        _box_sdf("coffee_top", "0.2 -0.25 0.42 0 0 0", "1.10 0.62 0.05", rgba="0.62 0.42 0.26 1"),
        _box_sdf("coffee_leg1", "-0.26 -0.48 0.20 0 0 0", "0.05 0.05 0.40", rgba="0.25 0.20 0.16 1"),
        _box_sdf("coffee_leg2", "0.66 -0.48 0.20 0 0 0", "0.05 0.05 0.40", rgba="0.25 0.20 0.16 1"),
        _box_sdf("coffee_leg3", "-0.26 -0.02 0.20 0 0 0", "0.05 0.05 0.40", rgba="0.25 0.20 0.16 1"),
        _box_sdf("coffee_leg4", "0.66 -0.02 0.20 0 0 0", "0.05 0.05 0.40", rgba="0.25 0.20 0.16 1"),
        # Objects on coffee table
        _box_sdf("book_stack", "0.05 -0.22 0.48 0 0 0.25", "0.28 0.20 0.07", rgba="0.18 0.44 0.68 1"),
        _box_sdf("mug", "0.42 -0.30 0.50 0 0 0", "0.10 0.10 0.11", rgba="0.88 0.38 0.26 1"),
        # Potted plant in south-east corner
        _box_sdf("plant_pot", "2.35 -1.85 0.20 0 0 0", "0.34 0.34 0.40", rgba="0.72 0.38 0.24 1"),
        _box_sdf("plant_bush_1", "2.35 -1.85 0.62 0 0 0.4", "0.48 0.48 0.48", rgba="0.18 0.48 0.24 1"),
        _box_sdf("plant_bush_2", "2.35 -1.85 0.92 0 0 0.9", "0.32 0.32 0.34", rgba="0.24 0.58 0.28 1"),
        # Colorful storage boxes on north-west corner
        _box_sdf("box_1", "-1.45 1.85 0.28 0 0 0.18", "0.56 0.56 0.56", rgba="0.74 0.56 0.36 1"),
        _box_sdf("box_2", "-1.45 1.85 0.72 0 0 -0.22", "0.38 0.38 0.32", rgba="0.24 0.52 0.62 1"),
    ]

    model_config = """<?xml version="1.0"?>
<model>
  <name>sample_room</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author><name>room-3dgs-sim</name></author>
  <description>Furnished, textured synthetic room for testing video -> 3DGS -> Gazebo mapping.</description>
</model>
"""
    model_sdf = f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="sample_room">
    <static>true</static>
    {''.join(links)}
  </model>
</sdf>
"""
    (MODEL_DIR / "model.config").write_text(model_config)
    (MODEL_DIR / "model.sdf").write_text(model_sdf)

    world_sdf = f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="sample_room_world">
    <physics name="1ms" type="ignored">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <scene>
      <ambient>0.65 0.65 0.65 1</ambient>
      <background>0.18 0.20 0.24 1</background>
      <shadows>false</shadows>
    </scene>

    <light type="point" name="ceiling_lamp_main">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 2.75 0 0 0</pose>
      <diffuse>0.95 0.92 0.85 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <attenuation>
        <range>15</range>
        <constant>0.4</constant>
        <linear>0.05</linear>
        <quadratic>0.01</quadratic>
      </attenuation>
    </light>

    <light type="point" name="fill_lamp_1">
      <cast_shadows>false</cast_shadows>
      <pose>2.0 1.4 2.4 0 0 0</pose>
      <diffuse>0.55 0.58 0.64 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <attenuation><range>12</range><constant>0.5</constant><linear>0.08</linear><quadratic>0.01</quadratic></attenuation>
    </light>

    <light type="point" name="fill_lamp_2">
      <cast_shadows>false</cast_shadows>
      <pose>-2.0 -1.4 2.4 0 0 0</pose>
      <diffuse>0.55 0.52 0.48 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <attenuation><range>12</range><constant>0.5</constant><linear>0.08</linear><quadratic>0.01</quadratic></attenuation>
    </light>

    <include>
      <uri>file://{MODEL_DIR.resolve()}</uri>
      <pose>0 0 0 0 0 0</pose>
    </include>

    <gui fullscreen="0">
      <camera name="user_camera">
        <pose>-2.1 -1.9 1.65 0 0.22 0.72</pose>
        <view_controller>orbit</view_controller>
      </camera>
    </gui>
  </world>
</sdf>
"""
    WORLD_PATH.write_text(world_sdf)
    print(f"[build_sample_room] Wrote {MODEL_DIR / 'model.sdf'}")
    print(f"[build_sample_room] Wrote {WORLD_PATH}")
    print(f"[build_sample_room] Textures: {len(textures)} files in {TEX_DIR}")


if __name__ == "__main__":
    tex = make_textures()
    write_gazebo_room(tex)
