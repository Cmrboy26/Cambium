"""Multi-orientation greedy box packer for voxel occupancy masks.

Pure geometry helpers shared by the Bridge map translator. Given a 3D bool
mask of solid cells, `pack` covers it with the fewest axis-aligned boxes
while reconstructing the mask exactly.

Strategy: each round, for every axis-aligned slice (all three orientations)
generate up to `k` large rectangles, extrude each along the slice axis while
the column stays fully solid, then greedily place the largest non-overlapping
candidates. Repeat until the mask is empty, then merge adjacent boxes with
identical cross-sections to a fixed point.
"""
import time


def max_rect_2d(mask):
    """Largest all-true axis-aligned rectangle in a 2D bool mask of shape (A, B).

    Classic row-by-row histogram method. Returns (area, (a0, a1, b0, b1)) with
    inclusive ranges along axis 0 and axis 1.
    """
    n_a, n_b = mask.shape
    heights = [0] * n_b
    best_area = 0
    best = (0, 0, 0, 0)
    for a in range(n_a):
        row = mask[a].tolist()
        heights = [h + 1 if v else 0 for h, v in zip(heights, row)]
        stack = []  # b-indices with strictly increasing heights
        for b in range(n_b + 1):
            cur = heights[b] if b < n_b else 0
            while stack and heights[stack[-1]] >= cur:
                top = stack.pop()
                left = (stack[-1] + 1) if stack else 0
                area = heights[top] * (b - left)
                if area > best_area:
                    best_area = area
                    h = heights[top]
                    best = (a + 1 - h, a, left, b - 1)
            if b < n_b:
                stack.append(b)
    return best_area, best


def merge_axis(boxes, axis):
    """Merge boxes adjacent along `axis` when their cross-sections match exactly."""
    groups = {}
    for b in boxes:
        lo_i, hi_i = axis, axis + 3
        key = tuple(b[i] for i in range(6) if i not in (lo_i, hi_i))
        groups.setdefault(key, []).append(b)
    out = []
    for group in groups.values():
        group.sort(key=lambda b: b[axis])
        cur = list(group[0])
        for b in group[1:]:
            if b[axis] == cur[axis + 3] + 1:
                cur[axis + 3] = b[axis + 3]
            else:
                out.append(tuple(cur))
                cur = list(b)
        out.append(tuple(cur))
    return out


def _boxes_overlap(a, b):
    """True if two inclusive (x0,y0,z0,x1,y1,z1) boxes share any cell."""
    return (a[0] <= b[3] and b[0] <= a[3] and
            a[1] <= b[4] and b[1] <= a[4] and
            a[2] <= b[5] and b[2] <= a[5])


def boxes_to_mask(boxes, shape):
    import numpy as np
    m = np.zeros(shape, dtype=bool)
    for (x0, y0, z0, x1, y1, z1) in boxes:
        m[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1] = True
    return m


def rects_topk(plane, k):
    """Up to k large disjoint rectangles from a 2D bool mask (iterative carve)."""
    rem = plane.copy()
    rects = []
    for _ in range(k):
        area, (a0, a1, b0, b1) = max_rect_2d(rem)
        if area == 0:
            break
        rects.append((area, a0, a1, b0, b1))
        rem[a0:a1 + 1, b0:b1 + 1] = False
    return rects


def _slab_all(rem, axis, lo, x0, y0, z0, x1, y1, z1):
    if axis == 0:
        s = rem[lo, y0:y1 + 1, z0:z1 + 1]
    elif axis == 1:
        s = rem[x0:x1 + 1, lo, z0:z1 + 1]
    else:
        s = rem[x0:x1 + 1, y0:y1 + 1, lo]
    return s.all()


def candidates(rem, k):
    """Candidate boxes: per-plane top-k rects extruded along the slice axis."""
    cands = []
    seen = set()
    n_x, n_y, n_z = rem.shape
    for axis in range(3):
        n = rem.shape[axis]
        for a in range(n):
            plane = rem[a] if axis == 0 else (rem[:, a, :] if axis == 1 else rem[:, :, a])
            if not plane.any():
                continue
            for area, p0, p1, q0, q1 in rects_topk(plane, k):
                if axis == 0:
                    box = [a, p0, q0, a, p1, q1]
                elif axis == 1:
                    box = [p0, a, q0, p1, a, q1]
                else:
                    box = [p0, q0, a, p1, q1, a]
                lo = hi = a
                while lo - 1 >= 0 and _slab_all(rem, axis, lo - 1, *box):
                    lo -= 1
                while hi + 1 < n and _slab_all(rem, axis, hi + 1, *box):
                    hi += 1
                if axis == 0:
                    box[0], box[3] = lo, hi
                elif axis == 1:
                    box[1], box[4] = lo, hi
                else:
                    box[2], box[5] = lo, hi
                box = tuple(box)
                if box in seen:
                    continue
                seen.add(box)
                vol = (box[3] - box[0] + 1) * (box[4] - box[1] + 1) * (box[5] - box[2] + 1)
                cands.append((vol, box))
    return cands


def pack(mask, k=2, verbose=True):
    """Pack a 3D bool mask into the fewest boxes; reconstructs the mask exactly.

    Returns a list of inclusive (x0, y0, z0, x1, y1, z1) boxes.
    """
    rem = mask.copy()
    boxes = []
    t0 = time.time()
    rnd = 0
    while True:
        rnd += 1
        cands = candidates(rem, k)
        if not cands:
            if rem.any():
                raise RuntimeError("stalled with cells remaining")
            break
        cands.sort(key=lambda c: -c[0])
        placed = []
        for vol, box in cands:
            if not any(_boxes_overlap(box, p) for p in placed):
                placed.append(box)
        for box in placed:
            x0, y0, z0, x1, y1, z1 = box
            rem[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1] = False
            boxes.append(box)
        if verbose and rnd % 5 == 0:
            print(f"  round {rnd}: +{len(placed)} -> {len(boxes)} boxes  ({time.time() - t0:.1f}s)")
    changed = True
    while changed:
        before = len(boxes)
        for axis in (0, 1, 2):
            boxes = merge_axis(boxes, axis)
        changed = len(boxes) < before
    if verbose:
        print(f"  done: {len(boxes)} boxes after merge  ({time.time() - t0:.1f}s)")
    return boxes
