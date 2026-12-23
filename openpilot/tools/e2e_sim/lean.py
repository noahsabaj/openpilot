"""Draw MetaDrive's road-marking map only where there is a road.

Stock MetaDrive 0.5.0 paints lane markings into one 2048 m square at 22 pixels per
meter: 45056 x 45056 bytes for a road a few hundred meters long. No GPU accepts a
texture that large, so Panda3D also builds reduced copies in RAM and uploads one.
Each world costs several gigabytes, most of it plain ground.

`install()` replaces that with a crop around the road. It keeps the stock pixel grid
and the stock reduction, and maps the shader lookup onto the crop. Crops start on
whole meters and span powers of two, so the lookup stays exact in float32. Outside
the crop the clamped border is the same ground value as before.

It also loads the 8192 px pedestrian skin at 2048 px. A walker covers at most a few
hundred pixels, so the GPU only ever samples mip levels far below that size.

Stock MetaDrive also does work nobody reads. Every camera renders on every tick even
when only the front one is captured, the offscreen main window renders the scene as
well, and the environment reads back its own copy of the front image. Those are
switched off. Cameras still render on exactly the ticks they are captured.
"""

from __future__ import annotations

import ctypes
import math
import sys

import cv2
import numpy as np
from metadrive.constants import MapTerrainSemanticColor, MetaDriveType, TerrainProperty
from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.engine import engine_utils
from metadrive.engine.asset_loader import AssetLoader
from metadrive.engine.core import engine_core
from metadrive.engine.core.terrain import Terrain
from metadrive.obs.image_obs import ImageObservation
from panda3d.core import ConfigVariableInt, Filename, NodePath, SamplerState, Shader, Texture, TexturePool, Vec2

from openpilot.tools.surround_lab.rig import View, require

from .scenarios import UrbanWorldWrapper
from .sensors import FixedRig, stress_rgb

LOOKUP = "texture(attribute_tex, terrain_uv)"
CROPPED = "texture(attribute_tex, (terrain_uv - attribute_origin) * attribute_scale)"
MARGIN_M = 6
SKIN_PX = 2048
STUB_WINDOW = (64, 48)
_stock, _shared = {}, {}


def extent(low, high, region, margin=MARGIN_M):
    """Whole-meter start and power-of-two length covering [low, high] plus a margin inside the region."""
    low, high = math.floor(low) - margin, math.ceil(high) + margin
    length = 16
    while length < region and length < high - low:
        length *= 2
    if length >= region:
        return 0, region
    return int(np.clip((low + high - length) // 2, 0, region - length)), length


def reduction(pixels, limit):
    """Halvings Panda3D applies before a texture fits the GPU."""
    steps = 0
    while pixels >> steps > limit:
        steps += 1
    return steps


class _Window:
    """Array-like target that lets the stock drawing code paint into a crop of its full canvas."""

    def __init__(self, x, y, width, height):
        self.x, self.y = x, y
        self.data = np.empty((height, width, 1), np.uint8)


def draw(game_map, center, region, scale, *, show_crosswalk=False):
    """The stock map, cropped. Returns (pixels, (x, y) start in meters, (width, height) in meters)."""
    size = region * scale
    layers = ("lane", "lane_line", "crosswalk") if show_crosswalk else ("lane", "lane_line")
    painted = []
    real = {name: getattr(cv2, name) for name in ("fillPoly", "polylines")}
    zeros = np.zeros

    # Record the stock drawing calls instead of copying the drawing code, so vertices and order cannot drift.
    class Canvas:
        shape = (size, size, 1)

        def __setitem__(self, key, value):
            self.ground = value

    canvas = Canvas()

    def record(name):
        def call(target, points, *args, **kwargs):
            if target is not canvas:
                return real[name](target, points, *args, **kwargs)
            painted.append((name, np.array(points), args, kwargs))
            return target

        return call

    def allocate(shape, *args, **kwargs):
        return canvas if list(shape) == [size, size, 1] else zeros(shape, *args, **kwargs)

    module = __import__(type(game_map).get_semantic_map.__module__, fromlist=["cv2"])
    try:
        for name in real:
            setattr(cv2, name, record(name))
        module.np = _Numpy(allocate)
        result = game_map.get_semantic_map(center, size=region, pixels_per_meter=scale, white_line_thickness=2, yellow_line_thickness=3, layer=layers)
    finally:
        module.np = np
        for name, function in real.items():
            setattr(cv2, name, function)
    if result is not canvas or not painted:
        raise RuntimeError("unexpected MetaDrive map drawing code")
    points = np.concatenate([p.reshape(-1, 2) for _, p, _, _ in painted])
    (x0, y0), (x1, y1) = points.min(0) / scale, points.max(0) / scale
    x, width = extent(max(0, x0), min(region, x1), region)
    y, height = extent(max(0, y0), min(region, y1), region)
    pixels = np.full((height * scale, width * scale, 1), canvas.ground, np.uint8)
    for name, p, args, kwargs in painted:
        real[name](pixels, p - np.array([x * scale, y * scale], p.dtype), *args, **kwargs)
    return pixels, (x, y), (width, height)


class _Numpy:
    def __init__(self, zeros):
        self.zeros = zeros

    def __getattr__(self, name):
        return getattr(np, name)


def texture_from(pixels, steps):
    """Panda3D's own reduction, applied to the crop."""
    full = Texture("road markings full")
    height, width = pixels.shape[:2]
    full.setup2dTexture(width, height, Texture.TUnsignedByte, Texture.F_red)
    full.setRamImage(pixels)
    if not steps:
        return full
    full.generateRamMipmapImages()
    small = Texture("road markings")
    small.setup2dTexture(width >> steps, height >> steps, Texture.TUnsignedByte, Texture.F_red)
    small.setRamImage(full.getRamMipmapImage(steps))
    return small


def _semantics(self, center):
    region, scale = self._semantic_map_size, self._semantic_map_pixel_per_meter
    if not self.engine.current_map:
        raise RuntimeError("lean terrain needs a map")
    pixels, start, span = draw(self.engine.current_map, center, region, scale, show_crosswalk=self.engine.global_config["show_crosswalk"])
    limit = self.engine.win.getGsg().getMaxTextureDimension()
    tex = texture_from(pixels, reduction(region * scale, limit))
    for wrap in (tex.setWrapU, tex.setWrapV):
        wrap(SamplerState.WM_clamp)
    self._lean = (tex, Vec2(start[0] / region, start[1] / region), Vec2(region / span[0], region / span[1]))


class _Skip:
    """Stands in for the stock texture so the full-size image is never stored."""

    def clearRamImage(self):
        pass

    setRamImage = clear = clearImage = lambda self, *_: None


def _reset(self, center):
    if not self.render:
        return _stock["reset"](self, center)
    self.semantic_tex = _Skip()
    return _stock["reset"](self, center)


def _get_terrain_semantics(self, center):
    _semantics(self, center)


def _set_terrain_shader(self, engine, _):
    tex, origin, scale = self._lean
    _stock["_set_terrain_shader"](self, engine, tex)
    self._mesh_terrain.set_shader_input("attribute_origin", origin)
    self._mesh_terrain.set_shader_input("attribute_scale", scale)


def _make_render_state(engine, vert, frag):
    source = open(AssetLoader.file_path("../shaders", frag), encoding="utf-8").read()
    if LOOKUP not in source:
        return _stock["make_render_state"](engine, vert, frag)
    declaration = "uniform sampler2D attribute_tex;"
    source = source.replace(declaration, declaration + "\nuniform vec2 attribute_origin;\nuniform vec2 attribute_scale;")
    source = source.replace(LOOKUP, CROPPED)
    vertex = open(AssetLoader.file_path("../shaders", vert), encoding="utf-8").read()
    node = NodePath("lean terrain")
    node.setShader(Shader.make(Shader.SL_GLSL, vertex, source))
    return node.getState()


def _init_pedestrian_model(cls):
    limit = ConfigVariableInt("max-texture-dimension")
    before = limit.getValue()
    limit.setValue(SKIN_PX)
    try:
        _stock["pedestrian"].__func__(cls)
    finally:
        limit.setValue(before)


def _configure(self, cfg):
    _stock["configure"](self, cfg)
    cfg["window_size"] = STUB_WINDOW


def _load_height_field_image(self, engine):
    if "heights" not in _shared:
        _stock["_load_height_field_image"](self, engine)
        # The array is already a copy. The 4096 px source image has no further use.
        source = engine.loader.loadTexture(AssetLoader.file_path("textures", "terrain", "heightfield.png"))
        engine.loader.unloadTexture(source)
        source.clearRamImage()
        self.heightfield_img.setflags(write=False)
        _shared["heights"] = self.heightfield_img
    self.heightfield_img = _shared["heights"]


TEXTURES = (
    ("skybox.jpg",),
    ("sidewalk", "color.png"),
    ("sidewalk", "normal.png"),
    ("grass1", "GroundGrassGreen002_COL_1K.jpg"),
    ("grass1", "GroundGrassGreen002_NRM_1K.jpg"),
    ("rock", "brown_mud_leaves_01_diff_1k.png"),
    ("rock", "brown_mud_leaves_01_nor_gl_1k.png"),
    ("rock", "brown_mud_leaves_01_rough_1k.png"),
    ("grass2", "grass_path_2_diff_1k.png"),
    ("grass2", "grass_path_2_nor_gl_1k.png"),
    ("grass2", "grass_path_2_rough_1k.png"),
    ("asphalt", "diff_2k.png"),
    ("asphalt", "normal_2k.png"),
    ("asphalt", "rough_2k.png"),
)


class _Nothing:
    """Replaces cleanup that a single-world process gets for free when it exits."""

    def __getattr__(self, _):
        return lambda *a, **k: 0


SHARED_TEXTURES = (
    "grass_tex",
    "grass_normal",
    "rock_tex",
    "rock_normal",
    "rock_rough",
    "rock_tex_2",
    "rock_normal_2",
    "rock_rough_2",
    "road_texture",
    "road_texture_normal",
    "road_texture_rough",
)


def _destroy(self):
    """Stock cleanup wipes the terrain images. They are shared now, so the next world would render without them."""
    if self.render:
        for name in SHARED_TEXTURES:
            setattr(self, name, _Nothing())
        self._lean = None
    _stock["destroy"](self)


def preload():
    """Load everything worlds share once, before forking. No graphics context is created."""
    # MetaDrive builds and closes an engine without a window before each offscreen one, to work around
    # its issue 632. The effect is process-wide, so once in the parent is enough. Closing it also empties
    # the asset caches, so it has to come first.
    engine_utils._fix_offscreen_rendering()
    engine_utils._fix_offscreen_rendering = lambda: None
    engine_core.gc = engine_core.ModelPool = engine_core.TexturePool = _Nothing()
    for parts in TEXTURES:
        if TexturePool.loadTexture(Filename(AssetLoader.file_path("textures", *parts))) is None:
            raise RuntimeError("missing texture " + parts[-1])
    image = Texture()
    image.read(Filename(AssetLoader.file_path("textures", "terrain", "heightfield.png")))
    heights = np.frombuffer(image.getRamImage().getData(), np.uint16).reshape(image.getYSize(), image.getXSize(), 1)
    step = image.getYSize() // TerrainProperty.map_region_size
    heights = np.array(heights[::step, ::step])
    heights.setflags(write=False)
    _shared["heights"] = heights
    Pedestrian.init_pedestrian_model()


def _activate(rig, on):
    if getattr(rig, "_ring_on", True) != on:
        for role, sensor in rig._sensors.items():
            if role != View.FRONT:
                for buffer in (sensor.buffer, *sensor.manager.buffers):
                    buffer.setActive(on)
        rig._ring_on = on


def _mount(self, engine, ego):
    self._ring_on = True
    for buffer in (engine.win, *engine.pbrpipe.manager.buffers):
        buffer.setActive(False)
    _stock["mount"](self, engine, ego)


def _world_step(self, steer, throttle):
    if self.rig is not None and len(self.rig.roles) > 1:
        _activate(self.rig, (self.step_idx + 1) % self.rig.stride == 0)
    return _stock["world_step"](self, steer, throttle)


def _capture(self, step):
    """FixedRig.capture with OpenCV's channel swap. Same checks, same pixels."""
    require(step == self.last_step + 1, "non-sequential camera tick")
    self.last_step = step
    active = step % self.stride == 0
    self.rgb = {}
    for role in self.roles if active else (View.FRONT,):
        bgr = self._sensors[role].get_rgb_array_cpu()
        require(bgr.shape == (self.size[1], self.size[0], 3) and bgr.dtype == np.uint8, "unexpected camera output")
        self.rgb[role] = stress_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.spec, step, role)
        self.captures[role] += 1
    if active:
        self.exposures += 1
    return self.rgb[View.FRONT]


def _observe(self, *_, **__):
    return self.state  # the environment's own image is never used here


def release():
    """Hand freed decode buffers back to the system. Call once a world is built."""
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def install():
    if _stock:
        return
    _stock["pedestrian"] = vars(Pedestrian)["init_pedestrian_model"]
    Pedestrian.init_pedestrian_model = classmethod(_init_pedestrian_model)
    _stock.update(configure=FixedRig.configure, mount=FixedRig.mount, world_step=UrbanWorldWrapper.step)
    FixedRig.configure, FixedRig.mount, FixedRig.capture, UrbanWorldWrapper.step = _configure, _mount, _capture, _world_step
    ImageObservation.observe = _observe
    for name in ("reset", "get_terrain_semantics", "_set_terrain_shader", "make_render_state", "_load_height_field_image", "destroy"):
        _stock[name] = getattr(Terrain, name)
    Terrain.reset = _reset
    Terrain.destroy = _destroy
    Terrain._load_height_field_image = _load_height_field_image
    Terrain.get_terrain_semantics = _get_terrain_semantics
    Terrain._set_terrain_shader = _set_terrain_shader
    Terrain.make_render_state = staticmethod(_make_render_state)


GROUND = MapTerrainSemanticColor.get_color(MetaDriveType.GROUND)
