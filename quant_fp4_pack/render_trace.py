"""Render a PR figure from the original quant_fp4_pack msopprof PipeTimeline."""

import argparse
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont

LANES = {
    "MTE2": ("搬入", "#008878"),
    "VECTOR": ("计算", "#6741CA"),
    "MTE3": ("写回", "#DB6616"),
    "SCALAR": ("标量", "#697D99"),
}
INK = "#102B46"
MUTED = "#476079"


def union(spans):
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def duration(spans):
    return sum(b - a for a, b in spans)


def read_trace(path):
    data = json.loads(path.read_text())
    tracks = defaultdict(lambda: defaultdict(list))
    for event in data["traceEvents"]:
        name, core = event["name"], event["pid"]
        if (
            event["ph"] != "X"
            or name not in LANES
            or name != event["tid"]
            or not re.fullmatch(r"core\d+\.veccore\d+", core)
        ):
            raise ValueError(f"Unexpected track {core}.{name}")
        # In Chrome Trace Event Format, ts and dur are in microseconds.
        a, d = event["ts"], event["dur"]
        if not (math.isfinite(a + d) and a >= 0 and d > 0):
            raise ValueError("Invalid timing")
        tracks[core][name].append((a, a + d))

    stats = {}
    for core, rows in tracks.items():
        if set(rows) != set(LANES):
            raise ValueError(f"Incomplete tracks on {core}")
        for key, intervals in rows.items():
            rows[key] = union(intervals)
        all_spans = union([s for spans in rows.values() for s in spans])
        dma = union(rows["MTE2"] + rows["MTE3"])
        vec = rows["VECTOR"]
        overlap = duration(dma) + duration(vec) - duration(union(dma + vec))
        stats[core] = (all_spans[-1][1] - all_spans[0][0], overlap, duration(vec))
    if not stats:
        raise ValueError("Empty trace")
    mid = median(span for span, _, _ in stats.values())
    # Select the closest observed span to the median, breaking ties by core name.
    choice = min(stats, key=lambda c: (round(abs(stats[c][0] - mid), 9), c))
    ratio = sum(t[1] for t in stats.values()) / sum(t[2] for t in stats.values())
    print(f"{len(data['traceEvents'])} events, {len(stats)} AIVs, overlap {ratio:.4%}")
    print(f"Median span {mid:.6f} us, selected {choice} ({stats[choice][0]:.6f} us)")
    print({k: round(duration(v), 6) for k, v in tracks[choice].items()})
    return choice, tracks[choice], ratio, len(stats)


def render(path, output):
    core, tracks, overlap, count = read_trace(path)
    scale = 2
    width, height = 1920, 1040
    im = Image.new("RGB", (width * scale, height * scale), "white")
    draw = ImageDraw.Draw(im)

    @lru_cache(None)
    def font(style, size):
        fonts = {
            "bold": "DejaVuSans-Bold.ttf",
            "mono": "DejaVuSansMono.ttf",
            "regular": "DejaVuSans.ttf",
            "zh": "wqy-microhei.ttc",
        }
        return ImageFont.truetype(fonts[style], size * scale)

    def label(x, y, msg, size=24, color=INK, style="regular", align="l"):
        draw.text(
            (x * scale, y * scale), msg, color, font(style, size), anchor=align + "m"
        )

    def rect(x, y, w, h, fill):
        draw.rectangle(
            (x * scale, y * scale, (x + w) * scale - 1, (y + h) * scale - 1), fill
        )

    end = max(b for intervals in tracks.values() for a, b in intervals)
    limit = math.ceil(end / 5) * 5
    left, right = 285, 1640
    focus = round(end / 2) - 3
    if focus <= 0:
        raise ValueError("Expected the long 8192 x 8192 pack trace")

    rect(0, 0, width, 163, "#F2F6FB")
    rect(58, 35, 8, 94, "#008878")
    label(91, 58, "quant_fp4_pack", 48, style="bold")
    label(
        91, 116, "Ascend 950DT   /   8192 × 8192   /   56 AIV   /   96 MiB", 27, MUTED
    )
    label(1848, 60, f"{overlap:.1%}", 54, "#00695D", "bold", "r")
    label(
        1848,
        119,
        f"向量忙时中与搬运重叠的比例 · {count} 个采样核",
        26,
        MUTED,
        "zh",
        "r",
    )

    def panel(top, start, stop, step, zoom):
        def xpos(t):
            return left + (t - start) * (right - left) / (stop - start)

        label(61, top, "稳态放大" if zoom else "采样全程", 32, INK, "zh")
        subtitle = f"{start}–{stop} µs" if zoom else core
        label(left, top, subtitle, 26, MUTED, "mono")
        label(1847, top, "窗口内忙时" if zoom else "轨道忙时", 24, MUTED, "zh", "r")
        y0 = top + 42
        for i in range(4):
            rect(left, y0 + 61 * i, right - left, 42, "#F1F5F9")
        if not zoom:
            rect(xpos(focus), y0 - 6, xpos(focus + 6) - xpos(focus), 237, "#DCE7F6")
        for t in range(start, stop + 1, step):
            x = xpos(t)
            rect(x, y0 - 5, 1, 239, "#CBD7E3")
            label(x, y0 + 262, str(t), 24, MUTED, "mono", "m")
        label(right + 29, y0 + 262, "µs", 24, MUTED)
        for i, (key, (text, color)) in enumerate(LANES.items()):
            y = y0 + 61 * i
            label(61, y + 21, key, 25, color, "bold")
            label(253, y + 21, text, 23, MUTED, "zh", "r")
            total = 0
            for a, b in tracks[key]:
                a, b = max(start, a), min(stop, b)
                if a < b:
                    total += b - a
                    rect(xpos(a), y + 3, max(1 / scale, xpos(b) - xpos(a)), 36, color)
            label(1847, y + 21, f"{total:.3f} µs", 24, INK, "mono", "r")
        if not zoom:
            for t in (focus, focus + 6):
                rect(xpos(t), y0 - 8, 2, 242, "#41628C")
            label(
                xpos(focus + 3),
                top,
                f"{focus}–{focus + 6} µs",
                24,
                "#355782",
                "bold",
                "m",
            )

    panel(219, 0, limit, 5, False)
    rect(60, 574, width - 120, 2, "#DFE7EF")
    panel(631, focus, focus + 6, 1, True)
    rect(0, 985, width, 55, "#F2F6FB")
    label(61, 1012, "msopprof   /   PipeTimeline", 21, MUTED, "mono")
    label(
        1847,
        1012,
        "按可见时长选取接近中位数的核，时间轴为采样时间，空白处未记录到该管线活动。",
        21,
        MUTED,
        "zh",
        "r",
    )
    im.resize((width, height), Image.Resampling.LANCZOS).save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="?", type=Path, default=Path("trace.json"))
    parser.add_argument("--output", type=Path, default=Path("trace.png"))
    args = parser.parse_args()
    render(args.trace, args.output)
