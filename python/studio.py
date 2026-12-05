"""Botanical point-lines studio on the GPU.

    python studio.py                 open the studio window
    python studio.py --shots out     render test frames to PNG without a window

Mouse: drag to turn, scroll to zoom, hover to scatter the points.
Keys: 1-7 flower, Space bloom again, T tour (morph through all), R auto-rotate, S screenshot, Esc quit.
"""

import argparse
import math
import os
import time

import moderngl
import numpy as np
import pygame

from flowers import FLOWERS, N_POINTS, make

rng = np.random.default_rng(11)
NAMES = list(FLOWERS)
TARGET = np.array([0.0, 0.0, 1.55])

QUAD_VS = """
#version 330
in vec2 in_vert;
out vec2 uv;
void main() { uv = in_vert * 0.5 + 0.5; gl_Position = vec4(in_vert, 0.0, 1.0); }
"""

POINT_VS = """
#version 330
in vec3 in_pos;
in vec3 in_col;
uniform mat4 u_mvp;
uniform float u_scale;
out vec3 v_col;
void main() {
    gl_Position = u_mvp * vec4(in_pos, 1.0);
    gl_PointSize = max(1.5, u_scale / gl_Position.w);
    v_col = in_col;
}
"""

POINT_FS = """
#version 330
in vec3 v_col;
uniform float u_gain;
out vec4 frag;
void main() {
    vec2 d = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(d, d);
    if (r2 > 1.0) discard;
    frag = vec4(v_col * exp(-r2 * 3.5) * u_gain, 1.0);
}
"""

LINE_VS = """
#version 330
in vec3 in_pos;
in vec3 in_col;
in vec2 in_sl;  // x: 0 at the point, 1 at the streak end; y: streak length in pixels
uniform mat4 u_mvp;
uniform vec2 u_res;
out vec3 v_col;
void main() {
    vec4 c = u_mvp * vec4(in_pos, 1.0);
    c.x += in_sl.x * in_sl.y * 2.0 / u_res.x * c.w;
    gl_Position = c;
    v_col = in_col * (1.0 - in_sl.x);
}
"""

LINE_FS = """
#version 330
in vec3 v_col;
uniform float u_gain;
out vec4 frag;
void main() { frag = vec4(v_col * u_gain, 1.0); }
"""

BRIGHT_FS = """
#version 330
in vec2 uv;
uniform sampler2D tex;
out vec4 frag;
void main() {
    vec3 c = texture(tex, uv).rgb;
    float l = max(c.r, max(c.g, c.b));
    frag = vec4(c * smoothstep(0.2, 1.0, l), 1.0);
}
"""

BLUR_FS = """
#version 330
in vec2 uv;
uniform sampler2D tex;
uniform vec2 u_dir;
out vec4 frag;
void main() {
    float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 c = texture(tex, uv).rgb * w[0];
    for (int i = 1; i < 5; i++) {
        c += texture(tex, uv + u_dir * float(i)).rgb * w[i];
        c += texture(tex, uv - u_dir * float(i)).rgb * w[i];
    }
    frag = vec4(c, 1.0);
}
"""

COMPOSITE_FS = """
#version 330
in vec2 uv;
uniform sampler2D scene;
uniform sampler2D bloom;
uniform float u_bloom;
uniform float u_exposure;
out vec4 frag;
void main() {
    vec3 c = texture(scene, uv).rgb + texture(bloom, uv).rgb * u_bloom;
    c = 1.0 - exp(-c * u_exposure);
    float v = length((uv - vec2(0.5, 0.58)) * vec2(1.0, 1.2));
    vec3 bg = mix(vec3(0.03, 0.035, 0.07), vec3(0.0), smoothstep(0.0, 0.75, v));
    frag = vec4(bg + c, 1.0);
}
"""

UI_FS = """
#version 330
in vec2 uv;
uniform sampler2D tex;
out vec4 frag;
void main() { frag = texture(tex, uv); }
"""


# ---------- math ----------

def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ease(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


def perspective(fovy, aspect, near, far):
    f = 1 / math.tan(fovy / 2)
    return np.array(
        [[f / aspect, 0, 0, 0], [0, f, 0, 0], [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]]
    )


def look_at(eye, target, up):
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    return np.array([[*s, -s @ eye], [*u, -u @ eye], [*-f, f @ eye], [0, 0, 0, 1]])


# ---------- studio ----------

class Studio:
    def __init__(self, ctx, fb_size, win_size):
        self.ctx = ctx
        self.W, self.H = fb_size
        self.win = win_size
        self.px = self.W / win_size[0]  # framebuffer pixels per window point (2 on Retina)

        t0 = time.perf_counter()
        self.data = {name: make(name) for name in NAMES}
        print(f"{len(NAMES)} flowers x {N_POINTS:,} points built in {time.perf_counter() - t0:.1f}s")

        self.idx = 4  # Lavender, as in the video
        self.bloom = 0.0
        self.morph = None
        self.morph_t = 0.0
        self.tour = False
        self.tour_wait = 0.0
        self.time = 0.0
        self.azim, self.elev, self.dist = -math.pi / 2, 0.14, 6.4
        self.auto_rotate = True
        self.hover = None

        n = N_POINTS
        self.off = np.zeros((n, 3), np.float32)
        self.vel = np.zeros((n, 3), np.float32)
        swirl = rng.normal(0, 1, (n, 3))
        self.scatter_dir = (swirl / np.linalg.norm(swirl, axis=1, keepdims=True)).astype(np.float32)

        self.streak_idx = rng.choice(n, n // 6, replace=False)
        m = len(self.streak_idx)
        lengths = rng.uniform(4, 34, m) * np.where(rng.random(m) < 0.8, 1, -0.6) * (self.H / 1000)
        sl = np.zeros((m * 2, 2), np.float32)
        sl[1::2, 0] = 1
        sl[:, 1] = np.repeat(lengths, 2)

        self._gl(n, m, sl)
        self.font = pygame.font.SysFont("helveticaneue,helvetica,arial", 14)
        self.font_small = pygame.font.SysFont("helveticaneue,helvetica,arial", 12)
        self.buttons = []
        self.ui_key = None

    # ----- GL objects -----

    def _gl(self, n, m, sl):
        ctx = self.ctx
        self.p_point = ctx.program(vertex_shader=POINT_VS, fragment_shader=POINT_FS)
        self.p_line = ctx.program(vertex_shader=LINE_VS, fragment_shader=LINE_FS)
        self.p_bright = ctx.program(vertex_shader=QUAD_VS, fragment_shader=BRIGHT_FS)
        self.p_blur = ctx.program(vertex_shader=QUAD_VS, fragment_shader=BLUR_FS)
        self.p_comp = ctx.program(vertex_shader=QUAD_VS, fragment_shader=COMPOSITE_FS)
        self.p_ui = ctx.program(vertex_shader=QUAD_VS, fragment_shader=UI_FS)

        self.b_pos = ctx.buffer(reserve=n * 12, dynamic=True)
        self.b_col = ctx.buffer(reserve=n * 12, dynamic=True)
        self.vao_points = ctx.vertex_array(self.p_point, [(self.b_pos, "3f", "in_pos"), (self.b_col, "3f", "in_col")])
        self.b_lpos = ctx.buffer(reserve=m * 24, dynamic=True)
        self.b_lcol = ctx.buffer(reserve=m * 24, dynamic=True)
        self.b_lsl = ctx.buffer(sl.tobytes())
        self.vao_lines = ctx.vertex_array(
            self.p_line, [(self.b_lpos, "3f", "in_pos"), (self.b_lcol, "3f", "in_col"), (self.b_lsl, "2f", "in_sl")]
        )

        quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes())
        self.q_bright, self.q_blur, self.q_comp, self.q_ui = (
            ctx.vertex_array(p, [(quad, "2f", "in_vert")]) for p in (self.p_bright, self.p_blur, self.p_comp, self.p_ui)
        )

        self.t_scene = ctx.texture((self.W, self.H), 4, dtype="f2")
        self.f_scene = ctx.framebuffer([self.t_scene])
        half = (self.W // 2, self.H // 2)
        self.t_ping = [ctx.texture(half, 4, dtype="f2") for _ in range(2)]
        for t in self.t_ping + [self.t_scene]:
            t.repeat_x = t.repeat_y = False
        self.f_ping = [ctx.framebuffer([t]) for t in self.t_ping]
        self.t_ui = ctx.texture(self.win, 4)

    # ----- controls -----

    def select(self, i):
        if i == self.idx and self.morph is None:
            return
        self.morph = self.base()
        self.morph_t = 0.0
        self.idx = i
        self.tour_wait = 0.0

    def rebloom(self):
        self.morph = None
        self.bloom = 0.0

    def press(self, action):
        if isinstance(action, int):
            self.select(action)
        elif action == "bloom":
            self.rebloom()
        elif action == "tour":
            self.tour = not self.tour
        elif action == "spin":
            self.auto_rotate = not self.auto_rotate

    # ----- simulation -----

    def base(self):
        d = self.data[NAMES[self.idx]]
        if self.morph is not None:
            pa, ca = self.morph
            e = ease(self.morph_t)
            s = math.sin(math.pi * e)
            pos = pa + (d["open"] - pa) * e
            col = ca + (d["col"] - ca) * e
            ang = s * 1.6 * (0.4 + pos[:, 2] / 3)  # twist around the stem axis while morphing
            x, y = pos[:, 0].copy(), pos[:, 1].copy()
            ca_, sa_ = np.cos(ang), np.sin(ang)
            pos[:, 0] = x * ca_ - y * sa_
            pos[:, 1] = x * sa_ + y * ca_
            pos += self.scatter_dir * (0.3 * s)
            col = col * (1 + 0.2 * s)
            return pos.astype(np.float32), col.astype(np.float32)

        t = self.bloom
        grow = smoothstep(0.0, 0.4, t)
        opening = smoothstep(0.3 + d["opens"] * 0.5, 0.6 + d["opens"] * 0.5, t)[:, None]
        pos = d["anchor"] * grow + (d["bud"] + (d["off"] - d["bud"]) * opening) * (0.25 + 0.75 * grow)
        shade = np.where(d["head"][:, None], 0.35 + 0.65 * opening, 1.0)
        return pos.astype(np.float32), (d["col"] * shade).astype(np.float32)

    def camera(self):
        ce = math.cos(self.elev)
        eye = TARGET + self.dist * np.array([ce * math.cos(self.azim), ce * math.sin(self.azim), math.sin(self.elev)])
        view = look_at(eye, TARGET, np.array([0.0, 0.0, 1.0]))
        self.fov = math.radians(38)
        mvp = perspective(self.fov, self.W / self.H, 0.1, 50) @ view
        return mvp, view[0, :3], view[1, :3]

    def scatter(self, pos, mvp, right, up, mouse, dt):
        """Spring physics: the mouse pushes nearby points away, springs pull them home."""
        if mouse is not None:
            clip = pos @ mvp[:, :3].T + mvp[:, 3]
            w = clip[:, 3]
            sx = (clip[:, 0] / w * 0.5 + 0.5) * self.W - mouse[0]
            sy = (0.5 - clip[:, 1] / w * 0.5) * self.H - mouse[1]
            radius = 120 * self.px
            near = np.nonzero((sx * sx + sy * sy < radius * radius) & (w > 0))[0]
            if near.size:
                dx, dy = sx[near], sy[near]
                d = np.sqrt(dx * dx + dy * dy) + 1e-3
                force = ((1 - d / radius) ** 2 * 30 * dt)[:, None]
                away = (dx / d)[:, None] * right - (dy / d)[:, None] * up + self.scatter_dir[near] * 0.7
                self.vel[near] += (away * force).astype(np.float32)
        self.vel -= self.off * (22 * dt)
        self.vel *= math.exp(-4.0 * dt)
        self.off += self.vel * dt

    def update(self, dt, mouse):
        self.time += dt
        if self.auto_rotate:
            self.azim += dt * 0.3
        if self.morph is not None:
            self.morph_t += dt / 2.6
            if self.morph_t >= 1:
                self.morph, self.bloom = None, 1.0
        elif self.bloom < 1:
            self.bloom = min(1.0, self.bloom + dt / 5.5)
        elif self.tour:
            self.tour_wait += dt
            if self.tour_wait > 4:
                self.select((self.idx + 1) % len(NAMES))

        pos, col = self.base()
        z = pos[:, 2]
        pos[:, 0] += 0.025 * np.sin(self.time * 0.9 + z * 1.1) * z / 3  # breeze
        pos[:, 1] += 0.018 * np.cos(self.time * 0.7 + z * 0.9) * z / 3
        self.mvp, right, up = self.camera()
        self.scatter(pos, self.mvp, right, up, mouse, min(dt, 1 / 30))
        pos += self.off
        # points knocked loose glow brighter
        col = col * (1 + np.minimum(np.linalg.norm(self.off, axis=1), 0.5)[:, None] * 1.6)

        self.b_pos.write(pos.tobytes())
        self.b_col.write(col.astype(np.float32).tobytes())
        s = self.streak_idx
        self.b_lpos.write(np.repeat(pos[s], 2, axis=0).tobytes())
        self.b_lcol.write(np.repeat(col[s], 2, axis=0).astype(np.float32).tobytes())

    # ----- drawing -----

    def render(self, target):
        ctx = self.ctx
        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        self.f_scene.use()
        self.f_scene.clear(0, 0, 0, 0)
        self.p_point["u_mvp"].write(self.mvp.T.astype("f4").tobytes())
        self.p_point["u_scale"] = 0.011 * (1 / math.tan(self.fov / 2)) * self.H / 2
        self.p_point["u_gain"] = 0.22
        self.vao_points.render(moderngl.POINTS)
        self.p_line["u_mvp"].write(self.mvp.T.astype("f4").tobytes())
        self.p_line["u_res"] = (self.W, self.H)
        self.p_line["u_gain"] = 0.14
        self.vao_lines.render(moderngl.LINES)

        ctx.disable(moderngl.BLEND)
        self.f_ping[0].use()
        self.t_scene.use(0)
        self.p_bright["tex"] = 0
        self.q_bright.render(moderngl.TRIANGLE_STRIP)
        hw, hh = self.W // 2, self.H // 2
        self.p_blur["tex"] = 0
        for radius in (1.0, 2.0, 3.5):
            for k, direction in enumerate(((radius / hw, 0.0), (0.0, radius / hh))):
                self.f_ping[1 - k].use()
                self.t_ping[k].use(0)
                self.p_blur["u_dir"] = direction
                self.q_blur.render(moderngl.TRIANGLE_STRIP)

        target.use()
        self.t_scene.use(0)
        self.t_ping[0].use(1)
        self.p_comp["scene"], self.p_comp["bloom"] = 0, 1
        self.p_comp["u_bloom"] = 0.85
        self.p_comp["u_exposure"] = 1.25
        self.q_comp.render(moderngl.TRIANGLE_STRIP)

        self.draw_ui()
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.t_ui.use(0)
        self.p_ui["tex"] = 0
        self.q_ui.render(moderngl.TRIANGLE_STRIP)

    def draw_ui(self):
        key = (self.idx, self.hover, self.tour, self.auto_rotate, self.morph is None)
        if key == self.ui_key:
            return
        self.ui_key = key
        w, h = self.win
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        name = NAMES[self.idx].upper()
        title = self.font_small.render(f"{name}  ·  POINT-LINES", True, (150, 150, 160))
        surf.blit(title, (w - title.get_width() - 24, 20))
        hint = "drag: эргүүлэх   scroll: zoom   hover: сарниулах   space: дэлбээлэх   1-7: цэцэг"
        surf.blit(self.font_small.render(hint, True, (95, 95, 105)), (24, 20))

        items = [(n, i) for i, n in enumerate(NAMES)] + [("Дэлбээлэх", "bloom"), ("Аялал", "tour"), ("Эргэлт", "spin")]
        pads, gap, font = 14, 8, self.font
        widths = [font.size(label)[0] + pads * 2 for label, _ in items]
        if sum(widths) + gap * len(items) > w - 32:
            pads, gap, font = 9, 5, self.font_small
            widths = [font.size(label)[0] + pads * 2 for label, _ in items]
        x = (w - sum(widths) - gap * (len(items) - 1)) / 2
        y = h - 58
        self.buttons = []
        for (label, action), bw in zip(items, widths):
            rect = pygame.Rect(int(x), y, bw, 32)
            on = action == self.idx or (action == "tour" and self.tour) or (action == "spin" and self.auto_rotate)
            fill = (235, 235, 240, 235) if on else (40, 40, 48, 200) if self.hover == action else (18, 18, 24, 170)
            pygame.draw.rect(surf, fill, rect, border_radius=16)
            pygame.draw.rect(surf, (90, 90, 100, 160), rect, width=1, border_radius=16)
            text = font.render(label, True, (15, 15, 20) if on else (210, 210, 220))
            surf.blit(text, text.get_rect(center=rect.center))
            self.buttons.append((rect, action))
            x += bw + gap
        self.t_ui.write(pygame.image.tobytes(surf, "RGBA", True))

    def button_at(self, pos):
        return next((a for r, a in self.buttons if r.collidepoint(pos)), None)


# ---------- window ----------

def run(size):
    pygame.init()
    gl = pygame.display.gl_set_attribute
    gl(pygame.GL_CONTEXT_MAJOR_VERSION, 4)
    gl(pygame.GL_CONTEXT_MINOR_VERSION, 1)
    gl(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    gl(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, True)
    gl(pygame.GL_MULTISAMPLESAMPLES, 0)
    pygame.display.set_mode(size, pygame.OPENGL | pygame.DOUBLEBUF)
    pygame.display.set_caption("Botanical Point-Lines Studio")
    ctx = moderngl.create_context()
    fb = tuple(ctx.screen.viewport[2:])
    studio = Studio(ctx, fb, size)

    clock = pygame.time.Clock()
    dragging = moved = False
    frames, last = 0, time.perf_counter()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                action = studio.button_at(e.pos)
                if action is not None:
                    studio.press(action)
                else:
                    dragging, moved = True, False
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                dragging = False
            elif e.type == pygame.MOUSEMOTION:
                studio.hover = studio.button_at(e.pos)
                if dragging:
                    moved = True
                    studio.azim -= e.rel[0] * 0.008
                    studio.elev = float(np.clip(studio.elev + e.rel[1] * 0.006, -0.6, 1.2))
            elif e.type == pygame.MOUSEWHEEL:
                studio.dist = float(np.clip(studio.dist * 0.93 ** e.y, 2.5, 12))
            elif e.type == pygame.KEYDOWN:
                if pygame.K_1 <= e.key <= pygame.K_7:
                    studio.select(e.key - pygame.K_1)
                elif e.key == pygame.K_SPACE:
                    studio.rebloom()
                elif e.key == pygame.K_t:
                    studio.press("tour")
                elif e.key == pygame.K_r:
                    studio.press("spin")
                elif e.key == pygame.K_s:
                    path = f"studio-{int(time.time())}.png"
                    save_png(ctx.screen, fb, path)
                    print("saved", path)

        dt = clock.tick(120) / 1000
        mx, my = pygame.mouse.get_pos()
        over_ui = studio.hover is not None or my > size[1] - 70
        mouse = None if (dragging and moved) or over_ui or not pygame.mouse.get_focused() else (mx * studio.px, my * studio.px)
        studio.update(dt, mouse)
        studio.render(ctx.screen)
        pygame.display.flip()

        frames += 1
        if time.perf_counter() - last > 1:
            pygame.display.set_caption(f"Botanical Point-Lines Studio  ·  {frames / (time.perf_counter() - last):.0f} fps")
            frames, last = 0, time.perf_counter()


def save_png(fbo, size, path):
    img = pygame.image.frombytes(fbo.read(components=3, viewport=(0, 0, *size)), size, "RGB", True)
    pygame.image.save(img, path)


def shots(folder, size=(900, 1000)):
    """Render test frames offscreen: every flower, a bloom sequence, a morph and a scatter."""
    os.makedirs(folder, exist_ok=True)
    pygame.font.init()
    ctx = moderngl.create_standalone_context(require=330)
    out = ctx.framebuffer([ctx.texture(size, 4)])
    st = Studio(ctx, size, size)
    st.auto_rotate = False

    def snap(name):
        st.update(1 / 60, None)
        st.render(out)
        save_png(out, size, os.path.join(folder, name + ".png"))

    t0 = time.perf_counter()
    for _ in range(20):
        st.update(1 / 60, None)
    print(f"update: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms/frame")

    for i, name in enumerate(NAMES):
        st.idx, st.morph, st.bloom = i, None, 1.0
        snap(f"{i + 1}-{name.lower().replace(' ', '_')}")
    st.idx = 4
    for b in (0.15, 0.45, 0.7):
        st.bloom = b
        snap(f"bloom-{int(b * 100)}")
    st.bloom = 1.0
    st.select(3)
    st.morph_t = 0.5
    snap("morph-50")
    st.morph, st.bloom = None, 1.0
    for _ in range(25):
        st.update(1 / 60, (size[0] * 0.5, size[1] * 0.3))
    snap("scatter")
    print("saved to", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", metavar="FOLDER", help="render test frames offscreen instead of opening a window")
    parser.add_argument("--size", default="1100x960", help="window size in points, e.g. 1100x960")
    args = parser.parse_args()
    if args.shots:
        shots(args.shots)
    else:
        run(tuple(int(v) for v in args.size.split("x")))
