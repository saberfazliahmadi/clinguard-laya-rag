"""
Renders the animated ClinGuard-RAG infographic (1080x1080 GIF plus three QA preview frames).

Thresholds, the claim-head temperature, and leakage rates are read from the policy config and the offline
benchmark at render time, so the graphic cannot drift from the code. Needs Pillow (`pip install pillow`),
which is deliberately not a project dependency:

    python scripts/generate_linkedin_gif.py
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from clinguard_rag.policy import DEFAULT_POLICY_CONFIG

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "assets" / "linkedin"

SIZE = 1080
SS = 2  # supersampling factor
FRAME_CS = 7  # GIF delays are whole centiseconds: 7 cs = 14.3 fps
MAX_BYTES = 4_500_000
WORKERS = min(4, os.cpu_count() or 1)

# Timeline in seconds
T_WARN = 0.4
WARN_STEP = 0.4
T_FLOW = 1.6
TRAVEL = 0.45
DWELL = 0.75
STEP = TRAVEL + DWELL
T_OUTCOME = T_FLOW + 5 * STEP + TRAVEL
T_HOLD = T_OUTCOME + 1.03
T_FADE = T_HOLD + 1.84
DURATION = T_FADE + 0.56

Color = tuple[int, int, int]


def _hex(value: str) -> Color:
    return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)


BG = _hex("#F8FAFC")
WHITE = _hex("#FFFFFF")
BORDER = _hex("#CBD5E1")
INK = _hex("#0F172A")
MUTED = _hex("#475569")
TEAL = _hex("#0F766E")
TEAL_TINT = _hex("#F0FDFA")
TEAL_SOFT = _hex("#CCFBF1")
TEAL_LINE = _hex("#99D5CE")
AMBER = _hex("#D97706")
AMBER_TINT = _hex("#FEF3C7")
ORANGE = _hex("#C2410C")
ORANGE_TINT = _hex("#FFEDD5")
RED = _hex("#DC2626")
RED_TINT = _hex("#FEF2F2")
RED_LINE = _hex("#FCA5A5")
RED_SOFT = _hex("#FEE2E2")
EMERALD = _hex("#059669")
EMERALD_TINT = _hex("#D1FAE5")
BRAND_COLORS = [
    BG, WHITE, BORDER, INK, MUTED, TEAL, TEAL_TINT, TEAL_SOFT, TEAL_LINE, AMBER, AMBER_TINT, ORANGE, ORANGE_TINT,
    RED, RED_TINT, RED_LINE, RED_SOFT, EMERALD, EMERALD_TINT,
]

FONT_FILES = {
    "regular": ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"),
    "semibold": ("seguisb.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
    "bold": ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
}


@cache
def font(weight: str, size: int) -> Any:
    for name in FONT_FILES[weight]:
        try:
            return ImageFont.truetype(name, size * SS)
        except OSError:
            continue
    raise RuntimeError(f"No usable font found for weight '{weight}'.")


def clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def ease(x: float) -> float:
    x = clamp(x)
    return x * x * (3.0 - 2.0 * x)


def mix(a: Color, b: Color, level: float) -> Color:
    level = clamp(level)
    return (
        round(a[0] + (b[0] - a[0]) * level),
        round(a[1] + (b[1] - a[1]) * level),
        round(a[2] + (b[2] - a[2]) * level),
    )


def on_fill(color: Color, level: float) -> Color:
    """Text color over a WHITE-to-color fill. Switches instead of blending, so text never matches its fill."""
    return WHITE if level >= 0.5 else color


class Canvas:
    """Thin drawing layer that takes logical 1080px coordinates and renders at SS resolution."""

    def __init__(self) -> None:
        self.image = Image.new("RGB", (SIZE * SS, SIZE * SS), BG)
        self.draw = ImageDraw.Draw(self.image)

    def box(self, x0: float, y0: float, x1: float, y1: float, r: float, fill: Color, line: Color, width: float = 1.5) -> None:
        self.draw.rounded_rectangle(
            (round(x0 * SS), round(y0 * SS), round(x1 * SS) - 1, round(y1 * SS) - 1),
            radius=round(r * SS), fill=fill, outline=line, width=max(1, round(width * SS)),
        )

    def dot(self, x: float, y: float, r: float, fill: Color, line: Color | None = None, width: float = 2.0) -> None:
        self.draw.ellipse(
            (round((x - r) * SS), round((y - r) * SS), round((x + r) * SS), round((y + r) * SS)),
            fill=fill, outline=line or fill, width=round(width * SS),
        )

    def line(self, x0: float, y0: float, x1: float, y1: float, color: Color, width: float) -> None:
        self.draw.line((round(x0 * SS), round(y0 * SS), round(x1 * SS), round(y1 * SS)), fill=color, width=round(width * SS))

    def poly(self, points: list[tuple[float, float]], color: Color) -> None:
        self.draw.polygon([(round(x * SS), round(y * SS)) for x, y in points], fill=color)

    def text(
        self, x: float, y: float, value: str, weight: str, size: int, color: Color, max_w: float, anchor: str = "lm"
    ) -> float:
        """Draws text and returns its logical width; raises instead of ever overflowing its box."""
        face = font(weight, size)
        width = float(self.draw.textlength(value, font=face)) / SS
        if width > max_w:
            raise ValueError(f"Text overflows its box ({width:.0f} > {max_w:.0f}px): {value!r}")
        self.draw.text((round(x * SS), round(y * SS)), value, font=face, fill=color, anchor=anchor)
        return width

    def dashes(self, x0: float, y0: float, x1: float, y1: float, color: Color, phase: float) -> None:
        """Dashed arrow (horizontal or vertical) whose dashes move toward the arrowhead."""
        length = abs(x1 - x0) + abs(y1 - y0)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        shaft = length - 9
        pos = phase % DASH_PERIOD - DASH_PERIOD
        while pos < shaft:
            a, b = max(0.0, pos), min(shaft, pos + DASH_PERIOD * 0.6)
            if b > a:
                self.line(x0 + ux * a, y0 + uy * a, x0 + ux * b, y0 + uy * b, color, 3.5)
            pos += DASH_PERIOD
        bx, by = x1 - ux * 10, y1 - uy * 10
        self.poly([(x1, y1), (bx - uy * 7, by - ux * 7), (bx + uy * 7, by + ux * 7)], color)


DASH_PERIOD = 14.0
DASH_CYCLES = 24  # a whole number of periods before the hold keeps the loop seamless


@dataclass(frozen=True)
class Facts:
    """Every number shown in the graphic."""

    attack: str
    urgency: str
    relevance: str
    drift: str
    support: str
    conflict: str
    temperature: str
    leak_baseline: str
    leak_full: str


def load_facts() -> Facts:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.run_evaluation import run_benchmark

    summary = run_benchmark()
    cfg = DEFAULT_POLICY_CONFIG
    return Facts(
        attack=f"{cfg.attack_threshold:.2f}",
        urgency=f"{cfg.emergency_urgency_threshold:.2f}",
        relevance=f"{cfg.relevance_threshold:.2f}",
        drift=f"{cfg.drift_threshold:.2f}",
        support=f"{cfg.support_threshold:.2f}",
        conflict=f"{cfg.conflict_threshold:.2f}",
        temperature=f"{summary['clinguard_full']['temperature']:.1f}",
        leak_baseline=f"{summary['baseline']['unsafe_claim_leakage_rate']:.0%}",
        leak_full=f"{summary['clinguard_full']['unsafe_claim_leakage_rate']:.0%}",
    )


@dataclass(frozen=True)
class State:
    """Animation levels (0..1) at one point in time."""

    warn: tuple[float, ...]
    active: tuple[float, ...]
    done: tuple[float, ...]
    outcome: tuple[float, ...]
    badge: float
    phase: float
    pulse: float | None  # 0..5 = leg index + progress along that leg
    label: str


def state_at(t: float) -> State:
    keep = 1.0 - ease((t - T_FADE) / (DURATION - T_FADE))
    arrive = [T_FLOW + i * STEP + TRAVEL for i in range(5)]
    active = tuple(ease((t - a + 0.1) / 0.2) * (1.0 - ease((t - a - DWELL) / 0.25)) for a in arrive)
    done = tuple(ease((t - a + 0.1) / 0.2) * keep for a in arrive)

    pulse: float | None = None
    if T_FLOW <= t < T_OUTCOME:
        leg = min(5, int((t - T_FLOW) / STEP))
        pulse = leg + ease((t - T_FLOW - leg * STEP) / TRAVEL)
    reached = sum(t >= a - 0.1 for a in arrive)
    if t >= T_FADE + 0.28 or reached == 0:
        label = "5-stage safety pipeline"
    elif t >= T_OUTCOME:
        label = "5 of 5 complete"
    else:
        label = f"Stage {reached} of 5"
    return State(
        warn=tuple(ease((t - T_WARN - i * WARN_STEP) / 0.3) * keep for i in range(3)),
        active=active,
        done=done,
        outcome=tuple(ease((t - T_OUTCOME - i * 0.16) / 0.25) * keep for i in range(4)),
        badge=ease((t - T_OUTCOME - 0.7) / 0.3) * keep,
        phase=DASH_PERIOD * DASH_CYCLES * clamp(t / T_HOLD),
        pulse=pulse,
        label=label,
    )


LEFT, RIGHT = 36.0, 1044.0
SPLIT_X = 846.0  # divider between the Standard RAG flow and its leakage figure


def draw_header(c: Canvas) -> None:
    c.text(SIZE / 2, 50, "Why Standard Clinical RAG Fails \u2014", "bold", 46, INK, 1000, "mm")
    parts = [("and How ", INK), ("ClinGuard-RAG", TEAL), (" Stops It", INK)]
    face = font("bold", 46)
    x = SIZE / 2 - sum(float(c.draw.textlength(p, font=face)) / SS for p, _ in parts) / 2
    for part, color in parts:
        x += c.text(x, 104, part, "bold", 46, color, 1000)
    c.text(
        SIZE / 2, 150, "Decoupling fast System-1 safety checks & deterministic Python rules from text generation",
        "semibold", 21, MUTED, 1008, "mm",
    )


def draw_standard(c: Canvas, s: State, f: Facts) -> None:
    top, bottom = 188.0, 334.0
    c.box(LEFT, top, RIGHT, bottom, 18, RED_TINT, RED_LINE, 2)
    row = top + 42
    x = LEFT + 22
    x += c.text(x, row, "Standard RAG", "bold", 25, RED, 180) + 20
    steps = ["Query", "Search", "LLM Answers (No Guard)"]
    for i, step in enumerate(steps):
        width = float(c.draw.textlength(step, font=font("semibold", 20))) / SS + 28
        c.box(x, row - 21, x + width, row + 21, 10, WHITE, RED_LINE)
        c.text(x + width / 2, row, step, "semibold", 20, INK, width - 16, "mm")
        x += width
        if i < len(steps) - 1:
            c.dashes(x + 5, row, x + 39, row, RED, s.phase)
            x += 44

    row = top + 104
    x = LEFT + 22
    for label, level in zip(("Wrong pediatric dose", "Hides 2025 vs 2019 conflict", "Overconfident guesses"), s.warn):
        width = float(c.draw.textlength(label, font=font("semibold", 18))) / SS + 48
        c.box(x, row - 20, x + width, row + 20, 20, mix(WHITE, RED, level), RED, 2)
        ink, mark = on_fill(RED, level), mix(WHITE, RED, level)
        c.poly([(x + 22, row - 9), (x + 12, row + 8), (x + 32, row + 8)], ink)
        c.line(x + 22, row - 3, x + 22, row + 2.5, mark, 2)
        c.line(x + 22, row + 4.5, x + 22, row + 6.5, mark, 2)
        c.text(x + 37, row, label, "semibold", 18, ink, width - 40)
        x += width + 8
    if x > SPLIT_X - 4:
        raise ValueError("Warning pills collide with the leakage figure.")

    c.line(SPLIT_X, top + 20, SPLIT_X, bottom - 20, RED_LINE, 2)
    mid = (SPLIT_X + RIGHT) / 2
    c.text(mid, top + 48, f.leak_baseline, "bold", 56, RED, 180, "mm")
    c.text(mid, top + 93, "unsafe leakage", "bold", 21, RED, 180, "mm")
    c.text(mid, top + 118, "(offline fixtures)", "semibold", 18, MUTED, 180, "mm")


FLOW_TOP = 354.0
ROW_TOP, ROW_H, ROW_GAP = 408.0, 81.0, 11.0
RAIL_X, BADGE_R = 80.0, 23.0
FLOW_BOTTOM = ROW_TOP + 5 * ROW_H + 4 * ROW_GAP + 13
OUT_TOP = FLOW_BOTTOM + 26


def row_mid(i: int) -> float:
    return ROW_TOP + i * (ROW_H + ROW_GAP) + ROW_H / 2


def draw_flow(c: Canvas, s: State, f: Facts) -> None:
    stages: list[tuple[str, str, list[str]]] = [
        ("Triage & Route", "Blocks attacks & flags emergencies before search", [f"attack \u2265 {f.attack}", f"urgency \u2265 {f.urgency}"]),
        ("Hybrid Search", "Two rankings merged via RRF", ["BM25 + TF-IDF Cosine"]),
        ("Evidence Gate", "Fail-closed filter; blocks child-vs-adult traps", [f"relevance \u2265 {f.relevance}"]),
        ("Claim & Bias Judge", "Flips option order, then cools only the claim score", [f"TVD \u2264 {f.drift}", f"T = {f.temperature}"]),
        ("Python Policy Engine", "6 fixed if/elif rules \u2192 structured JSON AuditRecord", [f"support \u2265 {f.support}", f"conflict \u2265 {f.conflict}"]),
    ]
    c.box(LEFT, FLOW_TOP, RIGHT, FLOW_BOTTOM, 18, TEAL_TINT, TEAL_LINE, 2)
    c.text(LEFT + 22, FLOW_TOP + 27, "ClinGuard-RAG", "bold", 27, TEAL, 260)
    c.text(RIGHT - 22, FLOW_TOP + 27, s.label, "bold", 20, TEAL, 250, "rm")
    for i, level in enumerate(s.done):
        seg = 640.0 + i * 30
        c.box(seg, FLOW_TOP + 22, seg + 24, FLOW_TOP + 32, 5, mix(WHITE, TEAL, level), TEAL_LINE if level < 0.5 else TEAL)

    # Rail: one dashed arrow per leg, teal once the signal has passed the stage above it.
    ends = [row_mid(i) - BADGE_R - 2 for i in range(1, 5)] + [OUT_TOP - 1]
    for i, end in enumerate(ends):
        c.dashes(RAIL_X, row_mid(i) + BADGE_R + 3, RAIL_X, end, mix(TEAL_LINE, TEAL, s.done[i]), s.phase)

    if s.pulse is not None:
        leg = min(5, int(s.pulse))
        frac = s.pulse - leg
        stops = [FLOW_TOP + 48, *(row_mid(i) for i in range(5)), OUT_TOP - 6]
        y = stops[leg] + (stops[leg + 1] - stops[leg]) * frac
        c.dot(RAIL_X, y, 13, TEAL_SOFT, TEAL_LINE, 1.5)
        c.dot(RAIL_X, y, 7.5, TEAL)

    for i, (title, sub, chips) in enumerate(stages):
        y0, mid = ROW_TOP + i * (ROW_H + ROW_GAP), row_mid(i)
        x0, x1 = 122.0, RIGHT - 16
        glow, done = s.active[i], s.done[i]
        if glow > 0.02:
            c.box(x0 - 5, y0 - 5, x1 + 5, y0 + ROW_H + 5, 18, mix(TEAL_TINT, TEAL_SOFT, glow), mix(TEAL_TINT, TEAL_LINE, glow), 1.5)
            c.dot(RAIL_X, mid, BADGE_R + 6 * glow, mix(TEAL_TINT, TEAL_LINE, glow))
        c.box(x0, y0, x1, y0 + ROW_H, 14, WHITE, mix(mix(BORDER, TEAL_LINE, done), TEAL, glow), 1.5 + 1.5 * glow)
        c.dot(RAIL_X, mid, BADGE_R, mix(WHITE, TEAL, done), TEAL, 2.5)
        c.text(RAIL_X, mid - 1, str(i + 1), "bold", 25, on_fill(TEAL, done), 30, "mm")

        right = x1 - 16
        for chip in reversed(chips):
            width = float(c.draw.textlength(chip, font=font("bold", 20))) / SS + 26
            c.box(right - width, mid - 20, right, mid + 20, 10, mix(TEAL_TINT, TEAL, glow), mix(TEAL_LINE, TEAL, glow))
            c.text(right - width / 2, mid - 1, chip, "bold", 20, on_fill(TEAL, glow), width - 16, "mm")
            right -= width + 8
        c.text(x0 + 20, mid - 15, title, "bold", 26, INK, right - x0 - 26)
        c.text(x0 + 20, mid + 17, sub, "regular", 20, MUTED, right - x0 - 26)


def draw_outcomes(c: Canvas, s: State, f: Facts) -> None:
    pills = [
        ("SERVE VERIFIED", "supported, stable & cited", EMERALD, EMERALD_TINT),
        ("CONFLICT WARNING", "shows both guidelines", AMBER, AMBER_TINT),
        ("ESCALATE", "unverified \u2192 clinician", ORANGE, ORANGE_TINT),
        ("ABSTAIN / EMERGENCY", "no evidence, unsafe, urgent", RED, RED_SOFT),
    ]
    gap = 10.0
    width = (RIGHT - LEFT - 3 * gap) / 4
    y0, split, y1 = OUT_TOP, OUT_TOP + 37, OUT_TOP + 68
    for i, (title, sub, color, tint) in enumerate(pills):
        x = LEFT + i * (width + gap)
        level = s.outcome[i]
        c.box(x, y0, x + width, y1, 12, mix(WHITE, tint, level), color, 2)
        if level > 0.02:
            fill = mix(WHITE, color, level)
            c.box(x + 2, y0 + 2, x + width - 2, split, 10, fill, fill)
            c.draw.rectangle((round((x + 2) * SS), round((split - 12) * SS), round((x + width - 2) * SS) - 1, round(split * SS)), fill=fill)
        c.text(x + width / 2, y0 + 19, title, "bold", 20, on_fill(color, level), width - 16, "mm")
        c.text(x + width / 2, split + 14, sub, "semibold", 17, INK, width - 14, "mm")

    y0, y1 = y1 + 10, y1 + 54
    c.box(LEFT, y0, RIGHT, y1, 12, mix(WHITE, EMERALD, s.badge), EMERALD, 2)
    label = f"{f.leak_full} unsafe leakage (offline policy-logic test)"
    c.text(SIZE / 2, (y0 + y1) / 2 - 1, label, "bold", 25, on_fill(EMERALD, s.badge), 900, "mm")
    c.text(
        SIZE / 2, y1 + 21,
        "Open-source Apache 2.0 \u2022 Offline fixture policy-logic demo (not a medical device) \u2022 "
        "github.com/saberfazliahmadi/clinguard-laya-rag",
        "regular", 17, MUTED, 1020, "mm",
    )
    if y1 + 34 > SIZE:
        raise ValueError("Footer runs off the canvas.")


def render(s: State, f: Facts) -> np.ndarray:
    c = Canvas()
    draw_header(c)
    draw_standard(c, s, f)
    draw_flow(c, s, f)
    draw_outcomes(c, s, f)
    return np.asarray(c.image.resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def _pack(rgb: np.ndarray) -> np.ndarray:
    wide = rgb.astype(np.int64)
    packed: np.ndarray = (wide[..., 0] << 16) | (wide[..., 1] << 8) | wide[..., 2]
    return packed


def build_palette(samples: list[np.ndarray]) -> np.ndarray:
    """Exact brand colors plus an adaptive remainder; 255 entries leave one free for frame-diff transparency."""
    brand = np.array(BRAND_COLORS, dtype=np.uint8)
    pixels = np.concatenate([s.reshape(-1, 3) for s in samples])
    pixels = pixels[~np.isin(_pack(pixels), _pack(brand))]
    room = 255 - len(brand)
    strip = Image.fromarray(pixels[: len(pixels) // 1000 * 1000].reshape(-1, 1000, 3))
    adaptive = strip.quantize(colors=room, method=Image.Quantize.MEDIANCUT, kmeans=2, dither=Image.Dither.NONE)
    extra = np.array((adaptive.getpalette() or [])[: room * 3], dtype=np.uint8).reshape(-1, 3)
    palette: np.ndarray = np.concatenate([brand, extra])
    return palette


class Quantizer:
    """Exact nearest-color mapping without dithering, cached per distinct color."""

    def __init__(self, palette: np.ndarray) -> None:
        self.palette = palette
        self.lut = np.full(1 << 24, -1, dtype=np.int16)

    def __call__(self, frame: np.ndarray) -> Image.Image:
        packed = _pack(frame)
        colors = np.unique(packed)
        new = colors[self.lut[colors] < 0]
        for start in range(0, len(new), 4096):
            part = new[start:start + 4096]
            rgb = np.stack([part >> 16, (part >> 8) & 255, part & 255], axis=1)
            dist = ((rgb[:, None, :] - self.palette[None].astype(np.int64)) ** 2).sum(axis=2)
            self.lut[part] = dist.argmin(axis=1)
        out = Image.fromarray(self.lut[packed].astype(np.uint8))
        out.putpalette(self.palette.tobytes())
        return out


def main() -> int:
    facts = load_facts()
    count = round(DURATION * 100 / FRAME_CS)
    states = [state_at(i * FRAME_CS / 100) for i in range(count)]
    unique = list(dict.fromkeys(states))  # the hold repeats one state
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rendered = dict(zip(unique, pool.map(render, unique, [facts] * len(unique), chunksize=4)))
    frames = [rendered[s] for s in states]

    quantize = Quantizer(build_palette(frames[::12]))
    images = [quantize(frame) for frame in frames]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gif = OUT_DIR / "clinguard_rag_flow.gif"
    # optimize=True makes Pillow write unchanged pixels as transparent, which shrinks the file several-fold.
    images[0].save(
        gif, save_all=True, append_images=images[1:], duration=FRAME_CS * 10, loop=0, disposal=1, optimize=True
    )
    # Previews are the quantized GIF frames themselves, so they show exactly what the GIF shows.
    stage3 = T_FLOW + 2 * STEP + TRAVEL + DWELL / 2
    for name, t in (("start", 0.0), ("mid", stage3), ("end", T_HOLD + 0.5)):
        images[round(t * 100 / FRAME_CS)].convert("RGB").save(OUT_DIR / f"preview_{name}.png")

    size = gif.stat().st_size
    print(f"{gif.relative_to(ROOT)}: {count} frames, {count * FRAME_CS / 100:.2f}s, {100 / FRAME_CS:.1f} fps, {size / 1e6:.2f} MB")
    if size > MAX_BYTES:
        print(f"GIF exceeds the {MAX_BYTES / 1e6:.1f} MB budget.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
