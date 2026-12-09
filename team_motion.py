"""
team_motion.py -- your team's motion data (Assignments 3 and 4).

A 6-axis IMU (like an MPU6050) held in the hand, read at 50 Hz:
    ax, ay, az   accelerometer, raw int16 counts, 8192 counts = 1 g   (range +-4 g)
    gx, gy, gz   gyroscope,     raw int16 counts, 65.5 counts = 1 deg/s (range +-500 deg/s)

Every example is a 2-second window: 100 samples x 6 channels, int16, exactly what a real
sensor driver would give you. Six gestures, someone standing at the door:

    idle    hand at rest (with tremor)
    wave    side to side, 1.5 to 3 times a second
    circle  drawing a circle in the air
    shake   fast, hard shaking
    knock   2 to 4 sharp knocks
    tilt    turning the hand over (the gravity direction changes)

The data is synthetic: physics-shaped signals with random hand orientation, speed, strength,
timing, sensor noise, bias and saturation, plus a "style" that depends on your team number.

    from team_motion import GESTURES, FS, train_list, test_list, get_window
    for wid, label in train_list(team):  x = get_window(team, wid)          # (100, 6) int16
    for wid, label in test_list(team):   x = get_window(team, wid, test=True)
"""
import zlib

import numpy as np

GESTURES = ["idle", "wave", "circle", "shake", "knock", "tilt"]
FS, WINDOW, CH = 50, 100, 6
ACC_LSB, GYRO_LSB = 8192.0, 65.5
TRAIN_PER_CLASS, TEST_PER_CLASS = 100, 20


def _rng(*key):
    return np.random.default_rng(zlib.crc32(("motion:" + ":".join(map(str, key))).encode()))


def _style(team):
    r = _rng(team, "style")
    return dict(amp=r.uniform(0.8, 1.25), speed=r.uniform(0.85, 1.15), tremor=r.uniform(0.6, 1.6),
                noise=r.uniform(0.8, 1.4))


def _rot(r, max_deg):
    """A random rotation matrix: how the sensor happens to sit in the hand."""
    a = np.radians(r.uniform(-max_deg, max_deg, 3))
    cx, cy, cz, sx, sy, sz = *np.cos(a), *np.sin(a)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _envelope(t, r, min_len=0.8):
    """When the gesture happens inside the 2 s window (smooth start and stop)."""
    length = r.uniform(min_len, 1.9)
    start = r.uniform(0, 2.0 - length)
    e = np.clip(np.minimum(t - start, start + length - t) / 0.15, 0, 1)
    return np.sin(e * np.pi / 2) ** 2, start, length


def _gesture(g, t, r, st):
    """Linear acceleration (g), angular rate (deg/s) and a gravity-direction track, in the hand frame."""
    n = len(t)
    acc, gyr = np.zeros((n, 3)), np.zeros((n, 3))
    grav = np.tile([0.0, 0.0, 1.0], (n, 1))
    A, S = st["amp"] * r.uniform(0.6, 1.4), st["speed"] * r.uniform(0.8, 1.2)
    if g == "idle":
        A *= 0.3
        drift = np.cumsum(r.normal(0, 0.004, (n, 3)), axis=0)
        acc += drift
        gyr += np.cumsum(r.normal(0, 0.4, (n, 3)), axis=0) * 0.3
    elif g == "wave":
        f = r.uniform(1.5, 3.0) * S
        env, _, _ = _envelope(t, r)
        ph = 2 * np.pi * f * t + r.uniform(0, 2 * np.pi)
        acc[:, 0] += 0.45 * A * np.sin(ph) * env
        acc[:, 1] += 0.08 * A * np.sin(2 * ph) * env
        gyr[:, 2] += 90 * A * np.cos(ph) * env
        gyr[:, 1] += 15 * A * np.sin(ph + 0.4) * env
    elif g == "circle":
        f = r.uniform(0.7, 1.4) * S * r.choice([-1, 1])
        env, _, _ = _envelope(t, r, 1.0)
        ph = 2 * np.pi * f * t + r.uniform(0, 2 * np.pi)
        acc[:, 0] += 0.35 * A * np.cos(ph) * env
        acc[:, 1] += 0.35 * A * np.sin(ph) * env
        gyr[:, 0] += 25 * A * np.sin(ph) * env
        gyr[:, 1] += 25 * A * np.cos(ph) * env
    elif g == "shake":
        f = r.uniform(3.5, 6.5) * S
        env, _, _ = _envelope(t, r, 0.6)
        ax = r.normal(size=3); ax[2] *= 0.5; ax /= np.linalg.norm(ax)
        ph = 2 * np.pi * f * t + r.uniform(0, 2 * np.pi)
        jitter = 1 + 0.25 * np.sin(2 * np.pi * r.uniform(0.3, 1) * t)
        acc += np.outer(1.6 * A * np.sin(ph) * jitter * env, ax)
        gyr += np.outer(220 * A * np.cos(ph) * env, np.cross(ax, [0, 0, 1]) + 0.2)
    elif g == "knock":
        k = r.integers(2, 5)
        start = r.uniform(0.1, 0.8)
        gap = r.uniform(0.18, 0.32) / S
        for j in range(k):
            t0 = start + j * gap + r.normal(0, 0.02)
            m = t >= t0
            d = t[m] - t0
            ring = np.exp(-d / 0.06) * np.cos(2 * np.pi * 7 * d)          # the hand rebounds after each knock
            acc[m, 2] += -2.2 * A * r.uniform(0.7, 1.3) * ring
            acc[m, 0] += 0.5 * A * r.normal() * ring
            gyr[m, 1] += 120 * A * r.uniform(0.6, 1.2) * ring
        acc[:, 0] += 0.05 * np.sin(2 * np.pi * 0.7 * t)                     # the arm moving to the door
    elif g == "tilt":
        env, start, length = _envelope(t, r, 0.7)
        angle = np.radians(r.uniform(60, 150)) * r.choice([-1, 1])
        prog = np.clip((t - start) / length, 0, 1)
        prog = 0.5 - 0.5 * np.cos(np.pi * prog)
        th = angle * prog
        axis = r.choice([0, 1])
        if axis == 0: grav = np.stack([np.zeros(n), np.sin(th), np.cos(th)], 1)
        else: grav = np.stack([np.sin(th), np.zeros(n), np.cos(th)], 1)
        rate = np.degrees(np.gradient(th, t))
        gyr[:, axis] += rate
        acc += r.normal(0, 0.03, (n, 3)) * env[:, None]
    return acc, gyr, grav


def _make(team, label, key):
    r = _rng(team, key)
    st = _style(team)
    t = np.arange(WINDOW) / FS
    acc, gyr, grav = _gesture(label, t, r, st)
    # physiological tremor and sensor noise
    tr = st["tremor"] * r.uniform(0.5, 1.5)
    f_tr = r.uniform(7, 11)
    acc += 0.01 * tr * np.sin(2 * np.pi * f_tr * t + r.uniform(0, 6.3, (3, 1))).T
    gyr += 1.5 * tr * np.sin(2 * np.pi * f_tr * t + r.uniform(0, 6.3, (3, 1))).T
    a = grav + acc
    R = _rot(r, 35)
    a, gyr = a @ R.T, gyr @ R.T
    a += r.normal(0, 0.012 * st["noise"], a.shape) + r.normal(0, 0.03, 3)       # noise + accel bias
    gyr += r.normal(0, 0.8 * st["noise"], gyr.shape) + r.normal(0, 3.0, 3)      # noise + gyro bias
    raw = np.concatenate([a * ACC_LSB, gyr * GYRO_LSB], axis=1)
    return np.clip(np.round(raw), -32768, 32767).astype(np.int16)                 # saturation, like the real chip


def train_list(team):
    """[(window_id, gesture), ...]: TRAIN_PER_CLASS per gesture, in a fixed shuffled order."""
    items = [(k * len(GESTURES) + i, g) for k in range(TRAIN_PER_CLASS) for i, g in enumerate(GESTURES)]
    order = _rng(team, "order").permutation(len(items))
    return [items[i] for i in order]


def test_list(team):
    """The held-out windows: never used for training."""
    items = [(k * len(GESTURES) + i, g) for k in range(TEST_PER_CLASS) for i, g in enumerate(GESTURES)]
    order = _rng(team, "torder").permutation(len(items))
    return [items[i] for i in order]


def get_window(team, window_id, test=False):
    """One 2-second window: int16 array (100, 6) = ax ay az gx gy gz."""
    label = GESTURES[window_id % len(GESTURES)]
    return _make(team, label, ("test" if test else "train", window_id))


if __name__ == "__main__":
    import sys
    team = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for wid, g in train_list(team)[:6]:
        x = get_window(team, wid)
        print(f"{g:7s} ax {x[:, 0].min():7d}..{x[:, 0].max():6d}  gz {x[:, 5].min():7d}..{x[:, 5].max():6d}")
