"""Reference events on CALVIN from recorded states (no language annotations needed).

object-state events: the frame at which a change of an object's state is completed.
  scene_obs layout (CALVIN env D): 0 sliding door, 1 drawer, 2 button, 3 switch, 4 lightbulb, 5 green LED,
  6:12 red block pose, 12:18 blue block pose, 18:24 pink block pose (first three = position, m).
  Articulated parts and blocks: frames whose per-frame change exceeds VEL are "moving"; moving frames
  less than GAP apart form one interval; an interval whose net change is at least MIN_CHANGE ends with
  an event at its last frame. The lightbulb and LED are binary; each toggle is an event.
gripper events: each change of the commanded gripper action (open <-> close).
Events of all objects closer than MERGE frames are merged into one (the later frame is kept).
"""
import numpy as np

VEL = 1e-3
GAP = 5
MERGE = 5
PARTS = {"door": ([0], 0.02), "drawer": ([1], 0.02), "button": ([2], 0.01), "switch": ([3], 0.02),
         "red block": ([6, 7, 8], 0.02), "blue block": ([12, 13, 14], 0.02), "pink block": ([18, 19, 20], 0.02)}


def _intervals(mask):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    out, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > GAP:
            out.append((s, p))
            s = i
        p = i
    out.append((s, p))
    return out


def _merge(ev):
    ev = sorted(ev)
    out = []
    for e in ev:
        if out and e - out[-1] < MERGE:
            out[-1] = e
        else:
            out.append(e)
    return out


def object_events(scene):
    ev = []
    for dims, mc in PARTS.values():
        x = scene[:, dims]
        v = np.linalg.norm(np.diff(x, axis=0), axis=1)
        for s, e in _intervals(v > VEL):
            if np.linalg.norm(x[e + 1] - x[s]) >= mc:
                ev.append(int(e + 1))
    for d in (4, 5):
        ev += [int(t + 1) for t in np.flatnonzero(np.diff(np.round(scene[:, d])) != 0)]
    return _merge(ev)


def gripper_events(grip):
    return _merge([int(t + 1) for t in np.flatnonzero(np.diff(grip) != 0)])


def clips(n_frames, length):
    return [(s, s + length) for s in range(0, n_frames - length + 1, length)]


def events_in(ev, s, e, margin=3):
    """Events strictly inside a clip (at least `margin` frames from either end), relative to its start."""
    return [t - s for t in ev if s + margin <= t <= e - margin]
