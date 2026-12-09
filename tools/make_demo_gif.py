"""Generate a 2x2 quad-view README demo GIF comparing all 4 controllers.

Runs Naive, Soft-Avoid, Feedforward, and UA-ADC simultaneously in PyBullet
across 4 scenes, compositing projected trajectories, target markers, and live
telemetry HUDs:
  1. Vertical Swap (N=2): Naive & Feedforward crash vs. Soft-Avoid & UA-ADC.
  2. Orbit Stack (N=8): Naive & Feedforward hit ground vs. Soft-Avoid & UA-ADC.
  3. Crossing Streams (N=8): Soft-Avoid widens vs. UA-ADC tracks tightly.
  4. Hover Column (N=3, 3x wake error): Feedforward overshoots vs. UA-ADC RLS.

Usage:
    python tools/make_demo_gif.py
    python tools/make_demo_gif.py --out docs/demo.gif
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFont

from src.experiments.catalog import make_controller, make_scenario
from src.sim.episode import (
    GROUND_CONTACT_Z,
    NEAR_COLLISION_DIST,
    EpisodeConfig,
    load_assumed_config,
    load_true_model,
    run_episode,
)

PANEL_W = 460
PANEL_H = 264
HUD_H = 58
QUAD_H = PANEL_H + HUD_H
HEADER_H = 42
GAP = 10
TOTAL_W = PANEL_W * 2 + GAP
TOTAL_H = HEADER_H + QUAD_H * 2 + GAP

DRONE_COLORS = [
    (0, 175, 215),    # cyan
    (235, 110, 35),   # orange
    (55, 165, 95),    # green
    (165, 85, 210),   # purple
    (220, 70, 130),   # pink
    (60, 120, 225),   # blue
    (195, 150, 30),   # gold
    (40, 175, 155),   # teal
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/consolab.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/consola.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _load_mono(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/lucon.ttf"]
        if bold
        else ["C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/lucon.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return _load_font(size, bold=bold)


FONT_TITLE = _load_font(17, bold=True)
FONT_SUB = _load_font(13, bold=True)
FONT_SMALL = _load_font(11, bold=False)
FONT_MONO = _load_mono(11, bold=False)
FONT_MONO_B = _load_mono(12, bold=True)
FONT_BADGE = _load_font(11, bold=True)


def _project_point(
    pt: np.ndarray,
    view_mat: Tuple[float, ...],
    proj_mat: Tuple[float, ...],
    width: int,
    height: int,
) -> Optional[Tuple[int, int]]:
    vm = np.array(view_mat, dtype=float).reshape((4, 4), order="F")
    pm = np.array(proj_mat, dtype=float).reshape((4, 4), order="F")
    v = np.array([pt[0], pt[1], pt[2], 1.0], dtype=float)
    clip = pm @ (vm @ v)
    if clip[3] <= 1e-5:
        return None
    ndc = clip[:3] / clip[3]
    if abs(ndc[0]) > 1.35 or abs(ndc[1]) > 1.35:
        return None
    px = int(round((ndc[0] * 0.5 + 0.5) * width))
    py = int(round((1.0 - (ndc[1] * 0.5 + 0.5)) * height))
    return px, py


def _pairwise_min_dist(pos: np.ndarray) -> float:
    n = pos.shape[0]
    if n < 2:
        return float("inf")
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    d[np.arange(n), np.arange(n)] = np.inf
    return float(d.min())


def _running_rmse_cm(res: Any, end_step: int) -> float:
    err = np.linalg.norm(res.pos[: end_step + 1] - res.ref[: end_step + 1], axis=2)
    return 100.0 * float(np.mean(np.sqrt(np.mean(err ** 2, axis=0))))


def _capture_episode_frames(
    scenario_key: str,
    controller_key: str,
    num_drones: int,
    duration: float,
    assumed_scale: float,
    cam_target: List[float],
    cam_dist: float,
    cam_yaw: float,
    cam_pitch: float,
    capture_every: int,
) -> Dict[str, Any]:
    sc = make_scenario(scenario_key, num_drones, duration)
    assumed_cfg = load_assumed_config(assumed_scale)
    ctrl = make_controller(controller_key, num_drones, assumed_config=assumed_cfg)
    true_model = load_true_model()

    view_mat = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=cam_target,
        distance=cam_dist,
        yaw=cam_yaw,
        pitch=cam_pitch,
        roll=0.0,
        upAxisIndex=2,
    )
    proj_mat = p.computeProjectionMatrixFOV(
        fov=46.0,
        aspect=PANEL_W / PANEL_H,
        nearVal=0.05,
        farVal=20.0,
    )

    frames: List[Dict[str, Any]] = []
    trail_pos: List[np.ndarray] = []
    total_steps = int(round(duration * 48))

    def on_step(step: int, t: float, info: Dict[str, Any]) -> None:
        trail_pos.append(info["positions"].copy())
        if step % capture_every != 0 and step != total_steps - 1:
            return
        w, h, rgb, _, _ = p.getCameraImage(
            width=PANEL_W,
            height=PANEL_H,
            viewMatrix=view_mat,
            projectionMatrix=proj_mat,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=info["client"],
        )
        arr = np.reshape(rgb, (h, w, 4))[:, :, :3].astype(np.uint8)
        ref_p, _ = sc.evaluate(t)
        frames.append({
            "step": step,
            "t": t,
            "img": Image.fromarray(arr),
            "pos": info["positions"].copy(),
            "ref": ref_p.copy(),
            "min_dist": float(info["min_dist"]),
            "confidence": info["confidence"].copy(),
            "blend": info["blend"].copy(),
            "conflict_risk": info["conflict_risk"].copy(),
            "theta": info["theta"].copy(),
            "is_ua": bool(info["is_ua"]),
            "trail": [p_.copy() for p_ in trail_pos[-36:]],
        })

    res = run_episode(sc, ctrl, true_model, EpisodeConfig(seed=0, gui=False), on_step=on_step)
    return {
        "frames": frames,
        "res": res,
        "view_mat": view_mat,
        "proj_mat": proj_mat,
    }


def _draw_quadrant(
    frame_data: Dict[str, Any],
    view_mat: Tuple[float, ...],
    proj_mat: Tuple[float, ...],
    panel_title: str,
    accent: Tuple[int, int, int],
    show_targets: bool,
    running_rmse_cm: float,
    worst_d: float,
    ever_ground: bool,
    hud_mode: str,
    baseline_note: str,
) -> Image.Image:
    img = frame_data["img"].copy()
    draw = ImageDraw.Draw(img, "RGBA")
    pos = frame_data["pos"]
    ref = frame_data["ref"]
    n = pos.shape[0]
    trail = frame_data["trail"]

    # Draw 3D projected trails
    for d in range(n):
        col = DRONE_COLORS[d % len(DRONE_COLORS)]
        pts = []
        for tr in trail:
            proj = _project_point(tr[d], view_mat, proj_mat, PANEL_W, PANEL_H)
            if proj is not None:
                pts.append(proj)
        if len(pts) >= 2:
            for i in range(1, len(pts)):
                alpha = int(50 + 165 * (i / len(pts)))
                draw.line([pts[i - 1], pts[i]], fill=(col[0], col[1], col[2], alpha), width=2)

    # Target rings + drone rings (+ text labels when N <= 3)
    for d in range(n):
        col = DRONE_COLORS[d % len(DRONE_COLORS)]
        if show_targets:
            rp = _project_point(ref[d], view_mat, proj_mat, PANEL_W, PANEL_H)
            if rp is not None:
                r = 9
                draw.ellipse([rp[0] - r, rp[1] - r, rp[0] + r, rp[1] + r],
                             outline=(25, 25, 25, 175), width=2)
                draw.line([(rp[0] - 4, rp[1]), (rp[0] + 4, rp[1])], fill=(25, 25, 25, 175), width=1)
                draw.line([(rp[0], rp[1] - 4), (rp[0], rp[1] + 4)], fill=(25, 25, 25, 175), width=1)

        dp = _project_point(pos[d], view_mat, proj_mat, PANEL_W, PANEL_H)
        if dp is not None:
            r = 10 if n <= 3 else 7
            draw.ellipse([dp[0] - r, dp[1] - r, dp[0] + r, dp[1] + r],
                         outline=(col[0], col[1], col[2], 220), width=2)
            if n <= 3:
                label = f"D{d}"
                if frame_data["is_ua"] and d > 0:
                    label += f" c={frame_data['confidence'][d]:.2f}"
                lx, ly = min(max(dp[0] + 11, 4), PANEL_W - 76), max(dp[1] - 8, 28)
                bbox = draw.textbbox((lx, ly), label, font=FONT_SMALL)
                draw.rectangle([bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1], fill=(255, 255, 255, 205))
                draw.text((lx, ly), label, fill=(20, 20, 20, 255), font=FONT_SMALL)

    # Top quadrant banner
    draw.rectangle([0, 0, PANEL_W, 25], fill=(20, 24, 32, 230))
    draw.rectangle([0, 0, 5, 25], fill=accent + (255,))
    draw.text((11, 4), panel_title, fill=(245, 247, 250, 255), font=FONT_SUB)

    # Latched safety badge
    if ever_ground:
        st_txt, st_col = "GROUND CONTACT", (215, 45, 45, 240)
    elif worst_d < NEAR_COLLISION_DIST:
        st_txt, st_col = "NEAR-COLLISION", (225, 125, 20, 240)
    else:
        st_txt, st_col = "SAFE", (35, 155, 85, 240)

    sb = draw.textbbox((0, 0), st_txt, font=FONT_BADGE)
    bw = (sb[2] - sb[0]) + 12
    draw.rounded_rectangle([PANEL_W - bw - 6, 4, PANEL_W - 6, 21], radius=4, fill=st_col)
    draw.text((PANEL_W - bw, 5), st_txt, fill=(255, 255, 255, 255), font=FONT_BADGE)

    # Compact HUD below quadrant
    full = Image.new("RGB", (PANEL_W, QUAD_H), (22, 26, 34))
    full.paste(img, (0, 0))
    hd = ImageDraw.Draw(full)

    y0 = PANEL_H + 6
    hd.text((10, y0), f"t={frame_data['t']:.2f}s | min_sep={worst_d:.3f}m | RMSE={running_rmse_cm:.2f}cm",
            fill=(230, 236, 246), font=FONT_MONO_B)

    y1 = y0 + 23
    if frame_data["is_ua"]:
        c_val = float(np.mean(frame_data["confidence"][1:])) if n > 1 else 0.0
        a_val = float(np.mean(frame_data["blend"][1:])) if n > 1 else 0.0
        r_val = float(np.max(frame_data["conflict_risk"]))
        th_val = float(np.mean(frame_data["theta"][1:])) if n > 1 else 1.0

        if hud_mode == "theta":
            items = [("c", c_val, (65, 185, 235)), ("a", a_val, (85, 205, 130)), ("th", th_val, (245, 195, 65))]
        else:
            items = [("c", c_val, (65, 185, 235)), ("a", a_val, (85, 205, 130)), ("r", r_val, (245, 115, 65))]

        x_cur = 10
        for name, val, col in items:
            hd.text((x_cur, y1), f"{name}={val:.2f}", fill=(215, 224, 238), font=FONT_MONO_B)
            bx = x_cur + 56
            bw_bar = 76
            hd.rounded_rectangle([bx, y1 + 2, bx + bw_bar, y1 + 12], radius=3, fill=(45, 52, 66))
            fw = int(round(bw_bar * min(max(val, 0.0), 1.0)))
            if fw > 0:
                hd.rounded_rectangle([bx, y1 + 2, bx + fw, y1 + 12], radius=3, fill=col)
            x_cur += 148
    else:
        if ever_ground:
            msg, mc = f"{baseline_note} -> ground crash", (255, 115, 115)
        elif worst_d < NEAR_COLLISION_DIST:
            msg, mc = f"{baseline_note} (<0.12m sep)", (255, 180, 90)
        else:
            msg, mc = baseline_note, (175, 186, 202)
        hd.text((10, y1), msg, fill=mc, font=FONT_MONO)

    return full


def _compose_quad_scene(
    scene_title: str,
    runs: Dict[str, Dict[str, Any]],
    show_targets: bool,
    hud_mode: str,
    notes: Dict[str, str],
    hold_frames: int = 12,
) -> List[Image.Image]:
    ctrls = [
        ("naive", "A: Naive (Downwash-Blind)", (160, 170, 185)),
        ("soft_avoid", "B: Soft-Avoid (Potential Field)", (70, 155, 235)),
        ("feedforward", "C: Feedforward (Fixed Model)", (230, 95, 85)),
        ("ua_adc", "D: UA-ADC (Ours — Adaptive)", (45, 200, 130)),
    ]
    n_frames = min(len(runs[k]["frames"]) for k, _, _ in ctrls)

    composed: List[Image.Image] = []
    for i in range(n_frames):
        quads: List[Image.Image] = []
        for k, label, accent in ctrls:
            fd = runs[k]["frames"][i]
            res = runs[k]["res"]
            step = fd["step"]
            rmse_cm = _running_rmse_cm(res, step)
            worst_d = min(_pairwise_min_dist(res.pos[s]) for s in range(step + 1))
            ever_ground = bool(np.any(res.pos[: step + 1, :, 2] < GROUND_CONTACT_Z))
            quads.append(
                _draw_quadrant(
                    fd,
                    runs[k]["view_mat"],
                    runs[k]["proj_mat"],
                    label,
                    accent,
                    show_targets,
                    rmse_cm,
                    worst_d,
                    ever_ground,
                    hud_mode,
                    notes.get(k, ""),
                )
            )

        canvas = Image.new("RGB", (TOTAL_W, TOTAL_H), (14, 17, 23))
        cd = ImageDraw.Draw(canvas)
        cd.rectangle([0, 0, TOTAL_W, HEADER_H], fill=(14, 17, 23))
        cd.text((12, 11), scene_title, fill=(248, 250, 252), font=FONT_TITLE)

        canvas.paste(quads[0], (0, HEADER_H))
        canvas.paste(quads[1], (PANEL_W + GAP, HEADER_H))
        canvas.paste(quads[2], (0, HEADER_H + QUAD_H + GAP))
        canvas.paste(quads[3], (PANEL_W + GAP, HEADER_H + QUAD_H + GAP))
        composed.append(canvas)

    if composed:
        composed.extend([composed[-1].copy() for _ in range(hold_frames)])
    return composed


def _run_quad(
    scenario_key: str,
    n: int,
    duration: float,
    assumed_scale: float,
    cam_target: List[float],
    cam_dist: float,
    cam_yaw: float,
    cam_pitch: float,
    capture_every: int,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for k in ("naive", "soft_avoid", "feedforward", "ua_adc"):
        out[k] = _capture_episode_frames(
            scenario_key, k, n, duration, assumed_scale,
            cam_target, cam_dist, cam_yaw, cam_pitch, capture_every,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 2x2 quad-view README demo GIF")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "demo.gif")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--capture-every", type=int, default=5, help="Control steps between frames (48 Hz)")
    args = ap.parse_args()

    scenes_cfg = [
        {
            "title": "1/4  Vertical Swap (N=2) — Conflict Override vs. Mid-Air Crashes",
            "scenario": "vertical_swap", "n": 2, "dur": 7.0, "scale": 1.0,
            "target": [0.0, 0.0, 1.12], "dist": 1.90, "yaw": 38.0, "pitch": -13.0,
            "targets": False, "hud": "risk",
            "notes": {
                "naive": "Blind vertical path",
                "soft_avoid": "Dodges wide safely",
                "feedforward": "Blind vertical path",
            },
        },
        {
            "title": "2/4  Orbit Stack (N=8) — Physical Thrust Limit & Wake Escape",
            "scenario": "orbit_stack", "n": 8, "dur": 7.0, "scale": 1.0,
            "target": [0.0, 0.0, 0.95], "dist": 2.45, "yaw": 35.0, "pitch": -20.0,
            "targets": False, "hud": "theta",
            "notes": {
                "naive": "Bottom drones saturate",
                "soft_avoid": "Dodges sideways, stays up",
                "feedforward": "Bottom drones saturate",
            },
        },
        {
            "title": "3/4  Crossing Streams (N=8) — Precision Tracking vs. Over-Avoidance",
            "scenario": "crossing_pair", "n": 8, "dur": 6.0, "scale": 1.0,
            "target": [0.0, 0.0, 1.05], "dist": 2.65, "yaw": 42.0, "pitch": -28.0,
            "targets": False, "hud": "risk",
            "notes": {
                "naive": "Slight wake sag at crossing",
                "soft_avoid": "Pushes streams apart unnecessarily",
                "feedforward": "Tight tracking (matched model)",
            },
        },
        {
            "title": "4/4  Hover Column (N=3, 3x Wake Error) — Online RLS Adaptation",
            "scenario": "hover_column_3d", "n": 3, "dur": 6.0, "scale": 3.0,
            "target": [0.0, 0.0, 1.32], "dist": 1.85, "yaw": 38.0, "pitch": -10.0,
            "targets": True, "hud": "theta",
            "notes": {
                "naive": "Ignores wake -> altitude sag",
                "soft_avoid": "Pushes sideways off targets",
                "feedforward": "3x model error -> overshoots high",
            },
        },
    ]

    all_frames: List[Image.Image] = []
    for idx, sc in enumerate(scenes_cfg, 1):
        print(f"[{idx}/4] Simulating {sc['scenario']} (N={sc['n']}, scale={sc['scale']})...")
        runs = _run_quad(
            sc["scenario"], sc["n"], sc["dur"], sc["scale"],
            sc["target"], sc["dist"], sc["yaw"], sc["pitch"], args.capture_every,
        )
        all_frames.extend(
            _compose_quad_scene(
                sc["title"], runs, sc["targets"], sc["hud"], sc["notes"], hold_frames=12,
            )
        )

    print(f"Quantizing {len(all_frames)} frames...")
    quantized = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT) for f in all_frames]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000 / args.fps))
    quantized[0].save(
        args.out,
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"[DONE] Saved {len(quantized)} frames ({len(quantized)/args.fps:.1f}s) -> {args.out} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
