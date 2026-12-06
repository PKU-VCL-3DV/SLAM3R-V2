import json
import math
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from .geometry import load_snapshot, read_manifest

VERTEX = """#version 330
uniform mat4 mvp;
uniform float size;
uniform vec3 clip_origin, clip_forward;
in vec3 p;
in vec3 c;
out vec3 color, point_position;
out float camera_depth;
flat out uint point_id;
void main() {
    gl_Position = mvp * vec4(p, 1);
    gl_PointSize = size;
    color = c;
    point_position = p;
    camera_depth = dot(p - clip_origin, clip_forward);
    point_id = uint(gl_VertexID);
}
"""
FRAGMENT = """#version 330
in vec3 color, point_position;
in float camera_depth;
flat in uint point_id;
uniform int round_points, clip_enabled;
uniform vec3 clip_origin, viewer_eye;
uniform float clip_fade, rear_density;
uniform vec2 tunnel_radius;
out vec4 f;
void main() {
    if (round_points == 1) {
        if (length(gl_PointCoord - vec2(.5)) > .5) discard;
        if (clip_enabled == 1) {
            float visibility = smoothstep(-clip_fade, 0., camera_depth);
            vec3 axis = clip_origin - viewer_eye;
            float t = clamp(dot(point_position - viewer_eye, axis)
                            / max(dot(axis, axis), 1e-8), 0., 1.);
            float distance = length(point_position - (viewer_eye + t * axis));
            float influence = (1. - smoothstep(tunnel_radius.x, tunnel_radius.y,
                                               distance)) * (1. - visibility);
            visibility = 1. - (1. - rear_density) * influence;
            uint hash = point_id * 1664525u + 1013904223u;
            hash ^= hash >> 16;
            if (float(hash & 65535u) / 65536. >= visibility) discard;
        }
    }
    f = vec4(color, 1);
}
"""


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-10:
        raise ValueError("View direction and up vector must define a valid camera")
    return vector / length


def look_at(eye, target, up):
    forward = unit(np.asarray(target) - eye)
    right = unit(np.cross(forward, up))
    camera_up = np.cross(right, forward)
    view = np.eye(4)
    view[:3, :3] = np.stack([right, camera_up, -forward])
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def ramp(t):
    stops = np.array([[0.15, 0.35, 0.9], [0.0, 0.72, 0.72], [1.0, 0.45, 0.15]])
    return (
        stops[0] * (1 - 2 * t) + stops[1] * 2 * t
        if t < 0.5
        else stops[1] * (2 - 2 * t) + stops[2] * (2 * t - 1)
    )


def settings(path):
    cfg = dict(
        camera_mode="global",
        width=1920,
        height=1080,
        output_fps=20.0,
        speed=1.0,
        sample_grid=[100, 100],
        point_size=1.8,
        initial_hold_seconds=0.5,
        loop_before_seconds=0.5,
        loop_after_seconds=0.5,
        final_hold_seconds=0.5,
        end_hold_seconds=1.0,
        eye_direction=[8, -10, -12],
        up=[0, -1, 0],
        follow_fov=65.0,
        follow_alpha=0.22,
        crf=20,
    )
    supplied = json.loads(Path(path).read_text())
    cfg.update(supplied)
    if cfg["camera_mode"] == "chase":
        cfg["point_size"] = supplied.get("chase_point_size", 3.4)
    if cfg["camera_mode"] not in ("global", "chase"):
        raise ValueError("camera_mode must be global or chase")
    for key in ["output_fps", "speed", "point_size"]:
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ["width", "height"]:
        if type(cfg[key]) is not int or cfg[key] <= 0 or cfg[key] % 2:
            raise ValueError("Video width and height must be positive even integers")
    for key in [
        "initial_hold_seconds",
        "loop_before_seconds",
        "loop_after_seconds",
        "final_hold_seconds",
        "end_hold_seconds",
    ]:
        if not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if not 0 < cfg["follow_alpha"] <= 1 or not 0 < cfg["follow_fov"] < 180:
        raise ValueError("follow_alpha must be in (0, 1] and FOV in (0, 180)")
    return cfg


class Scene:
    def __init__(self, root, meta, cfg):
        self.root, self.meta, self.cfg = root, meta, cfg
        self.grid = (
            meta["sample_grid"] if meta["geometry"] == "points" else cfg["sample_grid"]
        )
        from .geometry import candidate_pixels

        candidate_pixels(tuple(reversed(meta["resolution"])), self.grid, 0)
        self.n, self.capacity = meta["frames"], int(np.prod(self.grid))
        self.poses = np.zeros((self.n, 4, 4), np.float32)
        self.intrinsics = np.zeros((self.n, 3, 3), np.float32)
        self.counts = np.zeros(self.n, int)
        self.point_total = 0
        self.follow_id, self.follow_eye, self.follow_target = -1, None, None
        self._fit()
        self.ctx = moderngl.create_standalone_context(backend="egl")
        try:
            self._resources()
        except BaseException:
            self.ctx.release()
            raise

    def _fit(self):
        # Bound view-fitting samples instead of retaining full point clouds.
        samples, cameras, first_scale = [], [], None
        states = [("initial", i) for i in range(self.n)]
        states += [
            (event["directory"], i)
            for event in self.meta["events"]
            for i in event["frame_ids"]
        ]
        for directory, frame_id in tqdm(
            states, desc="Preparing replay view", unit="snapshot",
            dynamic_ncols=True,
        ):
            data = load_snapshot(self.root, self.meta, directory, frame_id, self.grid)
            xyz = data["xyz"]
            if len(xyz):
                samples.append(xyz[:: max(1, len(xyz) // 128)][:128])
                if first_scale is None:
                    first_scale = float(
                        np.median((xyz - data["c2w"][:3, 3]) @ data["c2w"][:3, 2])
                    )
            cameras.append(data["c2w"][:3, 3])
        cameras = np.asarray(cameras)
        cloud = np.concatenate(samples) if samples else cameras
        low, high = np.percentile(cloud, [0.5, 99.5], axis=0)
        low, high = np.minimum(low, cameras.min(0)), np.maximum(high, cameras.max(0))
        center = np.asarray(self.cfg.get("center", (low + high) / 2), float)
        direction = unit(self.cfg["eye_direction"])
        basis = look_at(direction, np.zeros(3), self.cfg["up"])[:2, :3]
        corners = np.array(
            [
                [x, y, z]
                for x in [low[0], high[0]]
                for y in [low[1], high[1]]
                for z in [low[2], high[2]]
            ]
        )
        extent = np.max(np.abs((corners - center) @ basis.T), axis=0)
        self.scale = float(
            self.cfg.get("scale", max(extent[1], extent[0] / (1264 / 880), 0.1) * 1.15)
        )
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("View scale must be finite and positive")
        self.radius = max(float(np.linalg.norm(high - low)), self.scale)
        distance = float(self.cfg.get("eye_distance", max(1.0, self.radius * 2)))
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("eye_distance must be finite and positive")
        eye = center + direction * distance
        self.global_view = look_at(eye, center, self.cfg["up"])
        self.basis = self.global_view[:2, :3]
        uv = cameras @ self.basis.T
        lo, hi = uv.min(0), uv.max(0)
        pad = np.maximum((hi - lo) * 0.12, 0.025)
        self.plot_low, self.plot_high = lo - pad, hi + pad
        self.depth_scale = max(
            first_scale if first_scale is not None else self.scale, 0.01
        )
        self.resolved_view = dict(
            center=center.tolist(), scale=self.scale, eye=eye.tolist()
        )

    def _resources(self):
        ctx = self.ctx
        ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        self.fbo = ctx.simple_framebuffer((1264, 880))
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.buffer = ctx.buffer(reserve=self.n * self.capacity * 24)
        self.blank = np.zeros((self.capacity, 6), np.float32)
        self.blank[:, :3] = 1e9
        for frame_id in range(self.n):
            self.buffer.write(
                self.blank.tobytes(), offset=frame_id * self.capacity * 24
            )
        self.vao = ctx.vertex_array(self.program, [(self.buffer, "3f 3f", "p", "c")])
        self.line_buffer = ctx.buffer(reserve=max(self.n * 24, 10000))
        self.line_vao = ctx.vertex_array(
            self.program, [(self.line_buffer, "3f 3f", "p", "c")]
        )
        font = self.cfg.get("font", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        self.fonts = {
            size: ImageFont.truetype(font, size) for size in [17, 20, 22, 25, 28]
        }
        bold_font = self.cfg.get(
            "bold_font", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        )
        self.bold_fonts = {
            size: ImageFont.truetype(bold_font, size) for size in [20, 22, 25, 28]
        }
        self.mvp = None

    def upload(self, directory, frame_id):
        data = load_snapshot(self.root, self.meta, directory, frame_id, self.grid)
        count = len(data["xyz"])
        if count > self.capacity:
            raise ValueError("Point count exceeds the manifest sampling capacity")
        block = self.blank.copy()
        block[:count, :3], block[:count, 3:] = data["xyz"], data["rgb"] / 255
        self.buffer.write(block.tobytes(), offset=frame_id * self.capacity * 24)
        self.poses[frame_id], self.intrinsics[frame_id] = (
            data["c2w"],
            data["intrinsics"],
        )
        self.point_total += count - self.counts[frame_id]
        self.counts[frame_id] = count

    def update_view(self, frame_id):
        aspect = 1264 / 880
        near, far = 0.001, max(100.0, self.radius * 10)
        if self.cfg["camera_mode"] == "chase":
            if self.follow_id == frame_id:
                return
            pose = self.poses[frame_id]
            forward, up = pose[:3, 2], np.asarray(self.cfg["up"], float)
            eye = (
                pose[:3, 3]
                - forward * self.cfg.get("follow_back", self.depth_scale * 0.25)
                + up * self.cfg.get("follow_height", self.depth_scale * 0.12)
            )
            target = pose[:3, 3] + forward * self.cfg.get(
                "follow_ahead", self.depth_scale * 0.6
            )
            alpha = self.cfg["follow_alpha"]
            self.follow_eye = (
                eye
                if self.follow_eye is None
                else self.follow_eye * (1 - alpha) + eye * alpha
            )
            self.follow_target = (
                target
                if self.follow_target is None
                else self.follow_target * (1 - alpha) + target * alpha
            )
            view = look_at(self.follow_eye, self.follow_target, up)
            focal = 1 / np.tan(np.deg2rad(self.cfg["follow_fov"]) / 2)
            projection = np.array(
                [
                    [focal / aspect, 0, 0, 0],
                    [0, focal, 0, 0],
                    [
                        0,
                        0,
                        -(far + near) / (far - near),
                        -2 * far * near / (far - near),
                    ],
                    [0, 0, -1, 0],
                ]
            )
            self.follow_id = frame_id
        else:
            view = self.global_view
            projection = np.diag(
                [1 / (self.scale * aspect), 1 / self.scale, -2 / (far - near), 1.0]
            )
            projection[2, 3] = -(far + near) / (far - near)
        self.mvp = projection @ view
        self.program["mvp"].write(self.mvp.astype("f4").T.tobytes())

    def lines(self, vertices, colors, width):
        vertices = np.asarray(vertices, dtype="f4")
        colors = np.broadcast_to(colors, vertices.shape)
        self.line_buffer.write(
            np.concatenate([vertices, colors], axis=1).astype("f4").tobytes()
        )
        self.ctx.line_width = width
        self.line_vao.render(moderngl.LINE_STRIP, vertices=len(vertices))

    def image(self, frame_id, badge=""):
        self.update_view(frame_id)
        ctx = self.ctx
        self.fbo.use()
        self.fbo.clear(0.955, 0.965, 0.978, 1, depth=1)
        ctx.enable(moderngl.DEPTH_TEST)
        chase = self.cfg["camera_mode"] == "chase"
        pose = self.poses[frame_id]
        self.program["clip_enabled"] = int(chase)
        self.program["clip_origin"].value = tuple(pose[:3, 3])
        self.program["clip_forward"].value = tuple(pose[:3, 2])
        self.program["viewer_eye"].value = tuple(
            self.follow_eye if chase else pose[:3, 3]
        )
        self.program["clip_fade"] = self.depth_scale * 0.5
        self.program["rear_density"] = 0.3
        self.program["tunnel_radius"].value = (
            self.depth_scale * 0.18,
            self.depth_scale * 0.65,
        )
        self.program["size"] = self.cfg["point_size"]
        self.program["round_points"] = 1
        self.vao.render(moderngl.POINTS, vertices=(frame_id + 1) * self.capacity)
        ctx.disable(moderngl.DEPTH_TEST)
        self.program["round_points"] = 0
        first = max(
            0,
            frame_id + 1 - self.cfg.get("trail_frames", 80 if chase else frame_id + 1),
        )
        poses = self.poses[first : frame_id + 1, :3, 3]
        colors = np.asarray(
            [ramp(i / max(self.n - 1, 1)) for i in range(first, frame_id + 1)]
        )
        if len(poses) > 1:
            self.lines(poses, [1.0, 1.0, 1.0], 6)
            self.lines(poses, colors, 3)
        w, h = self.meta["resolution"]
        pixels = np.asarray([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]])
        rays = pixels @ np.linalg.inv(self.intrinsics[frame_id]).T
        local = np.concatenate(
            [np.zeros((1, 3)), rays * self.cfg.get("frustum_size", self.scale * 0.025)]
        )
        pose = self.poses[frame_id]
        corners = local @ pose[:3, :3].T + pose[:3, 3]
        for edge in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]:
            self.lines(corners[list(edge)], [0.95, 0.2, 0.12], 3)
        scene = Image.frombytes(
            "RGB", (1264, 880), self.fbo.read(components=3, alignment=1)
        ).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        image = Image.new("RGB", (1920, 1080), (247, 249, 252))
        image.paste(scene, (624, 116))
        with Image.open(self.root / "rgb" / f"{frame_id:06d}.png") as source:
            rgb = source.convert("RGB")
            rgb.thumbnail((560, 312), Image.Resampling.LANCZOS)
            image.paste(
                rgb, (32 + (560 - rgb.width) // 2, 170 + (312 - rgb.height) // 2)
            )
        draw = ImageDraw.Draw(image)
        dark, gray = (25, 38, 57), (101, 116, 135)
        for xy, text, size, color, bold in [
            ((32, 109), "Input Video", 22, dark, True),
            ((420, 112), f"{frame_id / self.meta['fps']:05.2f} s", 20, gray, False),
            ((32, 140), f"{self.cfg['speed']:g}× speed", 17, gray, False),
            (
                (646, 166),
                "Chase View" if self.cfg["camera_mode"] == "chase" else "Global View",
                20,
                dark,
                True,
            ),
            ((32, 493), f"Frame   {frame_id + 1:,} / {self.n:,}", 25, dark, True),
            (
                (32, 535),
                f"Keyframes   {sum(i <= frame_id for i in self.meta['mem_ids'])}",
                22,
                gray,
                False,
            ),
            ((32, 574), f"Scene points   {self.point_total:,}", 22, gray, False),
            ((32, 632), "Trajectory", 20, dark, True),
        ]:
            font = self.bold_fonts[size] if bold else self.fonts[size]
            draw.text(xy, text, font=font, fill=color)
        draw.rounded_rectangle((32, 674, 592, 922), 12, fill=(236, 241, 247))
        uv = self.poses[: frame_id + 1, :3, 3] @ self.basis.T
        midpoint = (self.plot_high + self.plot_low) / 2
        factor = min(
            480 / (self.plot_high[0] - self.plot_low[0]),
            180 / (self.plot_high[1] - self.plot_low[1]),
        )
        coords = np.stack(
            [
                312 + (uv[:, 0] - midpoint[0]) * factor,
                798 - (uv[:, 1] - midpoint[1]) * factor,
            ],
            1,
        )
        for i in range(1, len(coords)):
            draw.line(
                [tuple(coords[i - 1]), tuple(coords[i])],
                fill=tuple((ramp(i / max(self.n - 1, 1)) * 255).astype(int)),
                width=3,
            )
        x, y = coords[-1]
        draw.ellipse(
            (x - 6, y - 6, x + 6, y + 6), fill=(244, 90, 49), outline="white", width=2
        )
        if badge:
            draw.rounded_rectangle(
                (650, 54, 1824, 149), 14, fill="white", outline=(235, 126, 63), width=3
            )
            draw.text((674, 80), badge, font=self.bold_fonts[28], fill=(235, 126, 63))
        draw.rectangle((32, 1035, 1888, 1041), fill=(222, 228, 236))
        draw.rectangle(
            (32, 1035, 32 + 1856 * (frame_id + 1) / self.n, 1041), fill=(31, 117, 214)
        )
        return image.resize(
            (self.cfg["width"], self.cfg["height"]), Image.Resampling.LANCZOS
        )


class VideoWriter:
    def __init__(self, output, cfg):
        self.output, self.cfg = output, cfg
        self.frames = 0
        self.clock = 0.0
        self.log = output.with_suffix(".ffmpeg.log").open("w")
        try:
            self.process = subprocess.Popen(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-n",
                    "-loglevel",
                    "warning",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{cfg['width']}x{cfg['height']}",
                    "-r",
                    str(cfg["output_fps"]),
                    "-i",
                    "-",
                    "-an",
                    "-map_metadata",
                    "-1",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    str(cfg["crf"]),
                    "-threads",
                    "4",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(output),
                ],
                stdin=subprocess.PIPE,
                stderr=self.log,
            )
        except BaseException:
            self.log.close()
            raise

    def emit(self, duration, scene, frame_id, badge=""):
        self.clock += duration
        target = int(math.floor(self.clock * self.cfg["output_fps"] + 0.5))
        if target > self.frames:
            raw = scene.image(frame_id, badge).tobytes()
            for _ in range(target - self.frames):
                self.process.stdin.write(raw)
                self.frames += 1

    def close(self, success):
        try:
            if success:
                self.process.stdin.close()
                if self.process.wait() != 0:
                    raise RuntimeError(
                        "FFmpeg encoding failed; see "
                        f"{self.output.with_suffix('.ffmpeg.log')}"
                    )
            else:
                try:
                    self.process.stdin.close()
                except BrokenPipeError:
                    pass
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            self.log.close()


def render(root, view_config, output, preview_frame=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    cfg = settings(view_config)
    meta = read_manifest(root)
    if preview_frame is not None and not 0 <= preview_frame < meta["frames"]:
        raise ValueError("Preview frame index is out of range")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    scene = Scene(root, meta, cfg)
    writer = None
    started = time.perf_counter()
    events = {}
    for event in meta["events"]:
        events.setdefault(event["frame"], []).append(event)
    event_reports = []
    try:
        if preview_frame is None:
            writer = VideoWriter(output, cfg)
        last = meta["frames"] - 1 if preview_frame is None else preview_frame
        for frame_id in tqdm(
            range(last + 1),
            desc="Rendering preview" if writer is None else "Rendering video",
            unit="source frame",
            dynamic_ncols=True,
        ):
            scene.upload("initial", frame_id)
            scene.update_view(frame_id)
            for event in events.get(frame_id, []):
                kind = event["kind"]
                before = (
                    cfg["initial_hold_seconds"]
                    if kind == "bootstrap"
                    else cfg["loop_before_seconds"]
                    if kind == "loop"
                    else 0.0
                )
                after = (
                    cfg["initial_hold_seconds"]
                    if kind == "bootstrap"
                    else cfg["loop_after_seconds"]
                    if kind == "loop"
                    else cfg["final_hold_seconds"]
                )
                report = dict(
                    id=event["id"],
                    kind=kind,
                    source_frame=frame_id,
                    frame_ids=event["frame_ids"],
                    video_frame_before=writer.frames if writer else None,
                )
                if writer:
                    writer.emit(
                        before,
                        scene,
                        frame_id,
                        "Loop Detected"
                        if kind == "loop"
                        else "G2C: Initial Refinement",
                    )
                # Upload the entire event before drawing its updated state.
                for changed_id in event["frame_ids"]:
                    if changed_id > frame_id:
                        raise ValueError("Event references an uncommitted future frame")
                    scene.upload(event["directory"], changed_id)
                report["video_frame_after_update"] = writer.frames if writer else None
                if writer:
                    writer.emit(
                        after,
                        scene,
                        frame_id,
                        "G2C: Automatic Update"
                        if kind == "loop"
                        else "G2C: Initial Refinement"
                        if kind == "bootstrap"
                        else "",
                    )
                report["video_frame_after_hold"] = writer.frames if writer else None
                event_reports.append(report)
            if writer:
                writer.emit(1 / (meta["fps"] * cfg["speed"]), scene, frame_id)
        if writer:
            writer.emit(cfg["end_hold_seconds"], scene, last)
            if writer.frames == 0:
                writer.emit(1 / cfg["output_fps"], scene, last)
            writer.close(True)
            frames = writer.frames
        else:
            scene.image(last).save(output)
            frames = 0
        report = dict(
            output=str(output),
            video_frames=frames,
            source_frames=meta["frames"],
            duration=frames / cfg["output_fps"],
            output_fps=cfg["output_fps"],
            input_fps=meta["fps"],
            playback_speed=cfg["speed"],
            resolution=[cfg["width"], cfg["height"]],
            events=event_reports,
            atomic_updates=True,
            geometry=meta["geometry"],
            filtering=meta.get("filtering"),
            sample_grid=list(scene.grid),
            resolved_view=scene.resolved_view,
            render_seconds=time.perf_counter() - started,
            settings=cfg,
        )
        output.with_suffix(".report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        return report
    except BaseException:
        if writer is not None:
            writer.close(False)
        raise
    finally:
        scene.ctx.release()
