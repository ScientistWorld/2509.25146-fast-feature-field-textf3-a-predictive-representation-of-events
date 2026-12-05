"""Hidden event-camera world for the F3 gym.

This module lives only in ``eval/test/``. It is the generating process behind
every event volume the gym ships (train / val / dev in ``data/events/``) and
behind the hidden test answers in ``eval/test/answers/``. Methods never see
this code: they learn from the fixed dataset files, the way they would learn
from a recorded event-camera dataset.

The simulator follows the standard event-camera model (ESIM-style): a scene's
log-intensity image is rendered at several sub-steps per time bin, and a pixel
emits an event whenever its log intensity has moved by more than its contrast
threshold since that pixel's last event. A time bin of the output volume is 1
where the pixel emitted at least one event during that bin (polarity ignored,
as in the paper's e(t, u) in {0, 1}).

Scene ingredients
  * background: band-limited random texture with sharpened blob boundaries and
    long bars, seen through a moving camera (translation, rotation, zoom and
    acceleration; a quarter of scenes have a static camera)
  * 0-4 foreground objects (ellipses, rectangles, convex polygons, thin bars)
    with their own stripe or noise texture, moving with their own velocity,
    angular velocity and acceleration, occluding each other and the background
  * sensor: per-pixel contrast-threshold mismatch fixed for the whole camera,
    per-crossing threshold jitter, a fixed set of hot pixels, background
    activity noise and event drop-outs

Regimes
  * ``std``   standard motion and event rates
  * ``shift`` faster motion, higher contrast thresholds and lower scene
              contrast (fewer events from structure), more background noise
              (a night-time / different-sensor-setting shift)
  * ``sub``   the ``std`` regime with the *past* events randomly subsampled to
              30% (the future targets keep every event)
"""

from __future__ import annotations

import numpy as np

HEIGHT = 48
WIDTH = 48
PAST_BINS = 6
FUTURE_BINS = 6
TOTAL_BINS = PAST_BINS + FUTURE_BINS
SUBSTEPS = 3
WARMUP_BINS = 3
CANVAS = 128
SUBSAMPLE_KEEP = 0.3

# Scene / sensor configuration of the shipped world (calibrated in hardening job 2,
# "preset A": the hand-written velocity-extrapolation brute force no longer beats F3).
CFG = dict(
    c_std=(0.22, 0.38),          # contrast threshold range, standard regime
    c_shift=(0.35, 0.55),        # contrast threshold range, shifted regime
    jitter=0.12,                 # per-crossing log-threshold noise
    ba_std=(0.003, 0.012),       # background-activity rate per voxel, standard
    ba_shift=(0.008, 0.024),     # background-activity rate per voxel, shifted
    n_hot=20,                    # fixed hot pixels of the sensor
    p_osc=0.4,                   # probability of periodic (gait-like) ego-motion
    osc_amp=(0.3, 0.8),          # its velocity amplitude, px / bin
    obj_omega=0.08,              # max object angular velocity, rad / bin
    obj_acc=0.04,                # object acceleration std, px / bin^2
    cam_acc=0.025,               # camera acceleration std, px / bin^2
    p_flicker_std=0.3,           # probability of a flickering light, standard
    p_flicker_shift=0.6,         # same, shifted (night-like) regime
    max_flicker=1,
)

# Hidden world entropy. Every split is drawn from SeedSequence([ENTROPY, split, index]).
_ENTROPY = 0x6A1F_93C4_D27B_5E08_B3A9_1C6D_F04E_8825
_SENSOR_STREAM = 0

SPLIT_STREAMS = {
    "train": (11, "std"),
    "val": (12, "std"),
    "dev_std": (21, "std"),
    "dev_shift": (22, "shift"),
    "dev_sub": (23, "sub"),
    "test_std": (31, "std"),
    "test_shift": (32, "shift"),
    "test_sub": (33, "sub"),
}


def _rng(*stream: int) -> np.random.Generator:
    return np.random.default_rng([_ENTROPY, *stream])


def _sensor():
    """Fixed-pattern properties of the (single) simulated camera."""
    rng = _rng(_SENSOR_STREAM)
    threshold_pattern = rng.standard_normal((HEIGHT, WIDTH))
    n_hot = CFG["n_hot"]
    hot_flat = rng.choice(HEIGHT * WIDTH, size=n_hot, replace=False)
    hot_rate = rng.uniform(0.25, 0.85, size=n_hot)
    return threshold_pattern, hot_flat // WIDTH, hot_flat % WIDTH, hot_rate


_THRESHOLD_PATTERN, _HOT_Y, _HOT_X, _HOT_RATE = _sensor()


def _smooth_noise(rng: np.random.Generator, n: int, sigma: float) -> np.ndarray:
    white = rng.standard_normal((n, n))
    f = np.fft.fftfreq(n)
    gauss = np.exp(-2.0 * (np.pi * sigma) ** 2 * (f[:, None] ** 2 + f[None, :] ** 2))
    out = np.real(np.fft.ifft2(np.fft.fft2(white) * gauss))
    return (out - out.mean()) / (out.std() + 1e-8)


def _bilinear(img: np.ndarray, yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
    h, w = img.shape
    yy = np.clip(yy, 0.0, h - 1.001)
    xx = np.clip(xx, 0.0, w - 1.001)
    y0 = np.floor(yy).astype(np.int64)
    x0 = np.floor(xx).astype(np.int64)
    fy = yy - y0
    fx = xx - x0
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    bottom = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def _soft(dist: np.ndarray, softness: float = 0.8) -> np.ndarray:
    return np.clip(0.5 - dist / softness, 0.0, 1.0)


def _background(rng: np.random.Generator, contrast: float) -> np.ndarray:
    blobs = _smooth_noise(rng, CANVAS, rng.uniform(4.0, 8.0))
    texture = _smooth_noise(rng, CANVAS, rng.uniform(1.2, 2.5))
    fine = _smooth_noise(rng, CANVAS, 0.7)
    a1 = rng.uniform(0.3, 0.8)
    sharp = rng.uniform(1.5, 4.0)
    a2 = rng.uniform(0.05, 0.3)
    a3 = rng.uniform(0.0, 0.1)
    canvas = a1 * np.tanh(sharp * blobs) + a2 * texture + a3 * fine
    yy, xx = np.mgrid[0:CANVAS, 0:CANVAS].astype(np.float64)
    for _ in range(int(rng.integers(0, 4))):
        ang = rng.uniform(0, np.pi)
        cy, cx = rng.uniform(20, CANVAS - 20, size=2)
        half_len = rng.uniform(10, 40)
        half_wid = rng.uniform(0.5, 1.5)
        u = np.cos(ang) * (xx - cx) + np.sin(ang) * (yy - cy)
        v = -np.sin(ang) * (xx - cx) + np.cos(ang) * (yy - cy)
        dist = np.maximum(np.abs(u) - half_len, np.abs(v) - half_wid)
        canvas = canvas + rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 0.8) * _soft(dist)
    return contrast * canvas


def _object(rng: np.random.Generator, speed: float, contrast: float) -> dict:
    kind = rng.choice(["ellipse", "rect", "polygon", "bar"], p=[0.3, 0.25, 0.3, 0.15])
    obj = {"kind": kind}
    if kind == "bar":
        obj["a"] = rng.uniform(8.0, 18.0)
        obj["b"] = rng.uniform(0.8, 2.0)
    elif kind == "polygon":
        k = int(rng.integers(3, 7))
        angles = np.sort(rng.uniform(0, 2 * np.pi, size=k))
        radii = rng.uniform(3.0, 9.0, size=k)
        pts = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
        # edge normals of the polygon through its vertices (convex hull order by angle)
        nxt = np.roll(pts, -1, axis=0)
        edge = nxt - pts
        normal = np.stack([edge[:, 1], -edge[:, 0]], axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
        offset = (normal * pts).sum(axis=1)
        sign = np.where(offset < 0, -1.0, 1.0)
        obj["normal"] = normal * sign[:, None]
        obj["offset"] = np.abs(offset)
    else:
        obj["a"] = rng.uniform(3.0, 10.0)
        obj["b"] = rng.uniform(2.0, 8.0)
    obj["c0"] = rng.uniform(-6.0, HEIGHT + 6.0, size=2)  # (y, x)
    obj["v"] = rng.uniform(-1.2, 1.2, size=2) * speed
    obj["acc"] = rng.normal(0.0, CFG["obj_acc"], size=2) * speed
    obj["phi0"] = rng.uniform(0, 2 * np.pi)
    obj["omega"] = rng.uniform(-CFG["obj_omega"], CFG["obj_omega"]) * speed
    obj["base"] = rng.uniform(-1.2, 1.2) * contrast
    if rng.random() < 0.5:
        obj["tex"] = "stripes"
        obj["amp"] = rng.uniform(0.1, 0.5) * contrast
        obj["lam"] = rng.uniform(3.0, 8.0)
        obj["psi"] = rng.uniform(0, np.pi)
        obj["phase"] = rng.uniform(0, 2 * np.pi)
    else:
        obj["tex"] = "noise"
        obj["amp"] = rng.uniform(0.1, 0.4) * contrast
        obj["patch"] = _smooth_noise(rng, 48, rng.uniform(1.0, 2.5))
    return obj


def _render_object(obj: dict, taus: np.ndarray, yy: np.ndarray, xx: np.ndarray):
    t = taus[:, None, None]
    cy = obj["c0"][0] + obj["v"][0] * t + 0.5 * obj["acc"][0] * t**2
    cx = obj["c0"][1] + obj["v"][1] * t + 0.5 * obj["acc"][1] * t**2
    phi = obj["phi0"] + obj["omega"] * t
    dy = yy[None] - cy
    dx = xx[None] - cx
    u = np.cos(phi) * dx + np.sin(phi) * dy
    v = -np.sin(phi) * dx + np.cos(phi) * dy
    kind = obj["kind"]
    if kind == "ellipse":
        a, b = obj["a"], obj["b"]
        dist = (np.sqrt((u / a) ** 2 + (v / b) ** 2) - 1.0) * min(a, b)
    elif kind in ("rect", "bar"):
        dist = np.maximum(np.abs(u) - obj["a"], np.abs(v) - obj["b"])
    else:
        n = obj["normal"]
        dist = np.max(n[:, 0][:, None, None, None] * u[None] + n[:, 1][:, None, None, None] * v[None]
                      - obj["offset"][:, None, None, None], axis=0)
    alpha = _soft(dist)
    if obj["tex"] == "stripes":
        proj = u * np.cos(obj["psi"]) + v * np.sin(obj["psi"])
        tex = obj["base"] + obj["amp"] * np.sin(2 * np.pi * proj / obj["lam"] + obj["phase"])
    else:
        tex = obj["base"] + obj["amp"] * _bilinear(obj["patch"], v + 24.0, u + 24.0)
    return alpha, tex


def simulate(rng: np.random.Generator, regime: str) -> np.ndarray:
    """Return one binary event volume of shape [TOTAL_BINS, HEIGHT, WIDTH] (uint8)."""
    shift = regime == "shift"
    speed = 1.6 if shift else 1.0
    contrast = rng.uniform(0.6, 1.0) if shift else 1.0
    c_global = rng.uniform(*CFG["c_shift"]) if shift else rng.uniform(*CFG["c_std"])
    r_ba = rng.uniform(*CFG["ba_shift"]) if shift else rng.uniform(*CFG["ba_std"])

    background = _background(rng, contrast)
    static = rng.random() < 0.25
    if static:
        v_cam = np.zeros(2)
        acc_cam = np.zeros(2)
        omega_cam = 0.0
        zoom_cam = 0.0
    else:
        v_cam = rng.uniform(-0.8, 0.8, size=2) * speed
        acc_cam = rng.normal(0.0, CFG["cam_acc"], size=2) * speed
        omega_cam = rng.uniform(-0.02, 0.02) * speed
        zoom_cam = rng.uniform(-0.015, 0.015) * speed
    # Periodic ego-motion (legged-robot gait / airframe vibration): an oscillating
    # image-plane velocity on top of the drift.
    osc = (not static) and rng.random() < CFG["p_osc"]
    osc_amp = rng.uniform(*CFG["osc_amp"]) * speed if osc else 0.0
    osc_period = rng.uniform(4.0, 9.0)
    osc_dir = rng.uniform(0, 2 * np.pi)
    osc_phase = rng.uniform(0, 2 * np.pi)
    # Flickering light sources fixed in the scene (street lamps, LEDs).
    p_flicker = CFG["p_flicker_shift"] if shift else CFG["p_flicker_std"]
    n_flicker = int(rng.integers(1, CFG["max_flicker"] + 1)) if rng.random() < p_flicker else 0
    flickers = [
        dict(
            c=CANVAS / 2.0 + rng.uniform(-22, 22, size=2),
            r=rng.uniform(1.2, 3.0),
            amp=rng.uniform(0.5, 1.2),
            period=rng.uniform(2.0, 5.0),
            phase=rng.uniform(0, 2 * np.pi),
        )
        for _ in range(n_flicker)
    ]
    n_obj = int(rng.choice([0, 1, 2, 3, 4], p=[0.1, 0.25, 0.3, 0.2, 0.15]))
    objects = [_object(rng, speed, contrast) for _ in range(n_obj)]

    n_frames = (WARMUP_BINS + TOTAL_BINS) * SUBSTEPS + 1
    taus = -WARMUP_BINS + np.arange(n_frames) / SUBSTEPS
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    cy_view, cx_view = (HEIGHT - 1) / 2.0, (WIDTH - 1) / 2.0
    t = taus[:, None, None]
    theta = omega_cam * t
    scale = np.exp(zoom_cam * t)
    ry = (yy - cy_view)[None]
    rx = (xx - cx_view)[None]
    # displacement of the oscillation: integral of osc_amp * sin(2 pi t / T + phase)
    w_osc = 2 * np.pi / osc_period
    osc_disp = osc_amp / w_osc * (np.cos(osc_phase) - np.cos(w_osc * t + osc_phase))
    canvas_y = (CANVAS / 2.0 + scale * (np.cos(theta) * ry + np.sin(theta) * rx) + v_cam[0] * t
                + 0.5 * acc_cam[0] * t**2 + np.sin(osc_dir) * osc_disp)
    canvas_x = (CANVAS / 2.0 + scale * (-np.sin(theta) * ry + np.cos(theta) * rx) + v_cam[1] * t
                + 0.5 * acc_cam[1] * t**2 + np.cos(osc_dir) * osc_disp)
    log_i = _bilinear(background, canvas_y, canvas_x)
    for fl in flickers:
        d2 = (canvas_y - fl["c"][0]) ** 2 + (canvas_x - fl["c"][1]) ** 2
        log_i = log_i + fl["amp"] * np.sin(2 * np.pi * t / fl["period"] + fl["phase"]) * np.exp(-d2 / (2 * fl["r"] ** 2))
    for obj in objects:
        alpha, tex = _render_object(obj, taus, yy, xx)
        log_i = log_i + alpha * (tex - log_i)

    threshold = c_global * np.exp(0.12 * _THRESHOLD_PATTERN + 0.05 * rng.standard_normal((HEIGHT, WIDTH)))
    reference = log_i[0].copy()
    volume = np.zeros((TOTAL_BINS, HEIGHT, WIDTH), dtype=bool)
    for k in range(1, n_frames):
        diff = log_i[k] - reference
        crossing = threshold * np.exp(CFG["jitter"] * rng.standard_normal((HEIGHT, WIDTH)))
        count = np.floor(np.abs(diff) / crossing)
        reference = reference + np.sign(diff) * count * crossing
        b = (k - 1) // SUBSTEPS - WARMUP_BINS
        if 0 <= b < TOTAL_BINS:
            volume[b] |= count >= 1

    volume &= rng.random(volume.shape) >= 0.02
    volume |= rng.random(volume.shape) < r_ba
    hot = rng.random((TOTAL_BINS, len(_HOT_RATE))) < _HOT_RATE[None, :]
    volume[:, _HOT_Y, _HOT_X] |= hot

    if regime == "sub":
        keep = rng.random((PAST_BINS, HEIGHT, WIDTH)) < SUBSAMPLE_KEEP
        volume[:PAST_BINS] &= keep
    return volume.astype(np.uint8)


def make_split(split: str, count: int) -> np.ndarray:
    stream, regime = SPLIT_STREAMS[split]
    out = np.zeros((count, TOTAL_BINS, HEIGHT, WIDTH), dtype=np.uint8)
    for i in range(count):
        out[i] = simulate(_rng(stream, i), regime)
    return out
