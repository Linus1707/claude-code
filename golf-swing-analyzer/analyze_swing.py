#!/usr/bin/env python3
"""Golf-Schwung-Analyse per Pose-Erkennung (MediaPipe Pose Landmarker).

Aufruf:
    python analyze_swing.py VIDEO [--view auto|face-on|dtl] [--hand right|left]
                                  [--fps N] [--out DIR] [--model pose.task]

Erzeugt im Ausgabeordner:
    annotated.mp4    Video mit Skelett, Phasen und Live-Werten
    keyframes.png    Ansprechen / Top / Treffmoment / Finish nebeneinander
    curves.png       Handhöhe, Handgeschwindigkeit, Kopfbewegung über die Zeit
    metrics.json     alle Messwerte
    report.md        Auswertung mit Bewertung und Übungsvorschlägen
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np

# MediaPipe-Landmark-Indizes
NOSE = 0
L_SH, R_SH = 11, 12
L_EL, R_EL = 13, 14
L_WR, R_WR = 15, 16
L_HIP, R_HIP = 23, 24
L_KN, R_KN = 25, 26
L_AN, R_AN = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32

SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
            (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31),
            (28, 30), (30, 32), (27, 31), (28, 32)]

PHASE_NAMES = {"address": "Ansprechen", "top": "Top", "impact": "Treffmoment", "finish": "Finish"}
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models",
                             "pose_landmarker_heavy.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")


# --------------------------------------------------------------------------- Pose
def run_pose(video_path: str, model_path: str, fps_override: float | None):
    from mediapipe import Image, ImageFormat
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (PoseLandmarker, PoseLandmarkerOptions,
                                               RunningMode)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Video kann nicht geöffnet werden: {video_path}")
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, px, world, vis = [], [], [], []
    opts = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
    with PoseLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(Image(image_format=ImageFormat.SRGB, data=rgb),
                                      int(i * 1000 / fps))
            if res.pose_landmarks:
                p = res.pose_landmarks[0]
                px.append([[q.x * w, q.y * h] for q in p])
                vis.append([q.visibility for q in p])
                world.append([[q.x, q.y, q.z] for q in res.pose_world_landmarks[0]])
            else:
                px.append([[np.nan, np.nan]] * 33)
                vis.append([0.0] * 33)
                world.append([[np.nan] * 3] * 33)
            frames.append(frame)
            i += 1
    cap.release()
    if not frames:
        sys.exit("Video enthält keine lesbaren Frames.")
    return frames, np.array(px, float), np.array(world, float), np.array(vis, float), fps


def fill_and_smooth(a: np.ndarray, win: int) -> np.ndarray:
    """Lücken (NaN) linear auffüllen und mit gleitendem Mittel glätten (entlang Achse 0)."""
    a = a.copy()
    flat = a.reshape(a.shape[0], -1)
    t = np.arange(flat.shape[0])
    for c in range(flat.shape[1]):
        col = flat[:, c]
        good = ~np.isnan(col)
        if good.sum() == 0:
            continue
        flat[:, c] = np.interp(t, t[good], col[good])
        if win > 1:
            k = np.ones(win) / win
            pad = np.pad(flat[:, c], (win // 2, win - 1 - win // 2), mode="edge")
            flat[:, c] = np.convolve(pad, k, mode="valid")
    return flat.reshape(a.shape)


# ------------------------------------------------------------------- Geometrie
def angle3(a, b, c) -> float:
    """Winkel bei b (Grad) zwischen den Strecken b->a und b->c."""
    v1, v2 = np.asarray(a) - b, np.asarray(c) - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def tilt_from_vertical(bottom, top) -> float:
    """Neigung der Strecke bottom->top gegenüber der Senkrechten (Grad, Bildkoordinaten)."""
    dx, dy = top[0] - bottom[0], bottom[1] - top[1]  # y nach oben positiv
    return float(np.degrees(np.arctan2(abs(dx), dy)))


def yaw(world_pts, i_left, i_right) -> float:
    """Drehwinkel der Linie links->rechts in der Horizontalebene (x-z) der 3D-Weltkoordinaten."""
    d = world_pts[i_right] - world_pts[i_left]
    return float(np.degrees(np.arctan2(d[2], d[0])))


def wrap(deg: float) -> float:
    return (deg + 180) % 360 - 180


# ------------------------------------------------------------- Phasenerkennung
@dataclass
class Phases:
    address: int
    top: int
    impact: int
    finish: int
    notes: list = field(default_factory=list)


def detect_phases(px: np.ndarray, fps: float, scale: float = 1.0) -> Phases:
    """Phasen aus der Handbahn relativ zum Körper (Hüftmitte, normiert auf Rumpflänge).

    Körperbezogen, damit Gehen, Zoomen oder Kamerawackeln vor/nach dem Schwung
    die Erkennung nicht stören.
    """
    hands = (px[:, L_WR] + px[:, R_WR]) / 2
    hip = (px[:, L_HIP] + px[:, R_HIP]) / 2
    sh = (px[:, L_SH] + px[:, R_SH]) / 2
    torso = np.maximum(np.linalg.norm(sh - hip, axis=1), 1e-6)
    rel = (hands - hip) / torso[:, None]          # y > 0: Hände unter der Hüfte
    ry = rel[:, 1]
    speed = np.linalg.norm(np.gradient(rel, axis=0), axis=1) * fps  # Rumpflängen/s
    n = len(ry)
    notes = []
    s2 = int(2 * fps)

    # Treffmoment-Kandidat: schnellste Hände in Hüfthöhe mit hohem Top kurz davor
    best, impact0 = -1.0, int(np.argmax(speed))
    for i in range(n):
        lo = max(0, i - s2)
        if ry[i] > -0.3 and i > lo and ry[lo:i].min() < -1.0 and speed[i] > best:
            best, impact0 = speed[i], i
    if best < 0:
        notes.append("Kein klarer Schwung erkannt (Hände nie über Kopfhöhe) - Werte mit Vorsicht lesen.")
    lo = max(0, impact0 - s2)
    top = int(lo + np.argmin(ry[lo:impact0])) if impact0 > lo else 0

    # Ansprechen: rückwärts vom Top bis die Hände wieder tief und ruhig sind
    # streng: auch eine langsame Ausholbewegung zählt schon zum Rückschwung
    calm = max(0.05 * speed[lo:impact0 + 1].max(), 0.3)
    address = None
    for i in range(top, -1, -1):
        if ry[i] > -0.3 and speed[i] < calm:
            address = i
            break
    if address is None:
        address = int(lo + np.argmax(ry[lo:top + 1]))
        notes.append("Kein ruhiger Ansprechmoment gefunden - Video startet evtl. mitten im Schwung.")

    # Treffmoment: erster Frame nach dem Top, an dem die Hände wieder auf Ansprechhöhe sind
    impact = impact0
    for i in range(top + 1, min(n, impact0 + int(0.3 * fps)) + 1):
        if i < n and ry[i] >= ry[address] - 0.05:
            impact = i
            break

    # Finish: nach dem Treffmoment Hände wieder hoch, dann zur Ruhe gekommen
    hi = min(n, impact + s2)
    after = np.arange(impact + 1, hi)
    finish = n - 1
    if len(after):
        peak_hi = int(after[np.argmin(ry[after])])
        finish = peak_hi
        for i in range(peak_hi, hi):
            if speed[i] < 0.2 * speed[top:impact + 1].max():
                finish = i
                break
    if not (address < top < impact <= finish):
        notes.append("Phasenreihenfolge unplausibel - Werte mit Vorsicht lesen.")
    return Phases(address, top, impact, finish, notes)


# ------------------------------------------------------------------- Metriken
def detect_view(px_addr, world_addr=None) -> str:
    """Face-On, wenn Schulter- und Hüftlinie beim Ansprechen eher parallel zur Bildebene liegen.

    Nutzt die geschätzte 3D-Tiefe (robust auch bei schräger Kamera); ohne 3D-Daten
    Rückfall auf das Verhältnis Schulterbreite zu Rumpflänge im Bild.
    """
    if world_addr is not None and not np.isnan(world_addr).any():
        angs = []
        for a, b in ((L_SH, R_SH), (L_HIP, R_HIP)):
            d = world_addr[b] - world_addr[a]
            angs.append(np.degrees(np.arctan2(abs(d[2]), abs(d[0]))))  # 0° = parallel zur Bildebene
        return "face-on" if np.mean(angs) < 45 else "dtl"
    sh_w = abs(px_addr[L_SH][0] - px_addr[R_SH][0])
    torso = abs((px_addr[L_SH][1] + px_addr[R_SH][1]) / 2 - (px_addr[L_HIP][1] + px_addr[R_HIP][1]) / 2)
    return "face-on" if sh_w > 0.45 * torso else "dtl"


def compute_metrics(px, world, ph: Phases, fps, view, hand):
    lead = dict(sh=L_SH, el=L_EL, wr=L_WR, hip=L_HIP, kn=L_KN, an=L_AN)
    trail = dict(sh=R_SH, el=R_EL, wr=R_WR, hip=R_HIP, kn=R_KN, an=R_AN)
    if hand == "left":
        lead, trail = trail, lead
    A, T, I, F = ph.address, ph.top, ph.impact, ph.finish
    P = lambda f, j: px[f, j]
    mid = lambda f, a, b: (px[f, a] + px[f, b]) / 2
    sh_w = float(np.linalg.norm(P(A, L_SH) - P(A, R_SH)))
    torso = float(np.linalg.norm(mid(A, L_SH, R_SH) - mid(A, L_HIP, R_HIP)))
    unit = sh_w if view == "face-on" else torso  # Normierungslänge in Pixel
    m: dict = {"view": view, "hand": hand, "fps": fps,
               "frames": {k: int(getattr(ph, k)) for k in PHASE_NAMES}}

    # Tempo
    back = (T - A) / fps
    down = (I - T) / fps
    m["tempo"] = {"backswing_s": round(back, 3), "downswing_s": round(down, 3),
                  "ratio": round(back / down, 2) if down > 0 else None}

    # Kopf (Nase) – Bewegung relativ zur Normierungslänge
    def head_shift(f):
        d = P(f, NOSE) - P(A, NOSE)
        return {"horizontal_pct": round(100 * d[0] / unit, 1),
                "vertical_pct": round(-100 * d[1] / unit, 1)}  # + = nach oben
    m["head"] = {"top": head_shift(T), "impact": head_shift(I)}

    # Richtungsvorzeichen: +1 = Richtung Ziel (face-on) bzw. Richtung Ball (DTL)
    if view == "face-on":
        dirn = np.sign(P(A, lead["sh"])[0] - P(A, trail["sh"])[0]) or 1.0
    else:
        dirn = np.sign(np.mean([P(A, L_FOOT)[0] - P(A, L_HEEL)[0],
                                P(A, R_FOOT)[0] - P(A, R_HEEL)[0]])) or 1.0
    m["head"]["direction_sign"] = float(dirn)

    # Körperwinkel
    def spine(f):
        return round(tilt_from_vertical(mid(f, L_HIP, R_HIP), mid(f, L_SH, R_SH)), 1)
    def elbow(f, side):
        return round(angle3(P(f, side["sh"]), P(f, side["el"]), P(f, side["wr"])), 1)
    def knee(f, side):
        return round(angle3(P(f, side["hip"]), P(f, side["kn"]), P(f, side["an"])), 1)

    m["spine_angle_deg"] = {k: spine(getattr(ph, k)) for k in PHASE_NAMES}
    m["lead_arm_angle_top_deg"] = elbow(T, lead)
    m["knee_flex_address_deg"] = {"lead": knee(A, lead), "trail": knee(A, trail)}
    m["lead_knee_impact_deg"] = knee(I, lead)
    m["trail_knee_top_deg"] = knee(T, trail)

    # Hüfte: Bewegung des Hüftmittelpunkts
    hip_shift = lambda f: round(100 * dirn * (mid(f, L_HIP, R_HIP)[0] - mid(A, L_HIP, R_HIP)[0]) / unit, 1)
    m["hip_shift_pct"] = {"top": hip_shift(T), "impact": hip_shift(I)}

    # Drehung (aus 3D-Weltkoordinaten, nur grobe Schätzung)
    if not np.isnan(world[[A, T, I]]).any():
        sh_turn = abs(wrap(yaw(world[T], L_SH, R_SH) - yaw(world[A], L_SH, R_SH)))
        hip_turn = abs(wrap(yaw(world[T], L_HIP, R_HIP) - yaw(world[A], L_HIP, R_HIP)))
        hip_open = wrap(yaw(world[I], L_HIP, R_HIP) - yaw(world[A], L_HIP, R_HIP))
        sh_open = wrap(yaw(world[I], L_SH, R_SH) - yaw(world[A], L_SH, R_SH))
        m["rotation_est_deg"] = {"shoulder_turn_top": round(sh_turn, 0),
                                 "hip_turn_top": round(hip_turn, 0),
                                 "x_factor_top": round(sh_turn - hip_turn, 0),
                                 "hips_open_impact": round(abs(hip_open), 0),
                                 "shoulders_open_impact": round(abs(sh_open), 0)}

    # Finish-Balance: Hüftmitte über dem vorderen Fuß?
    if view == "face-on":
        span = P(F, lead["an"])[0] - P(F, trail["an"])[0]
        pos = (mid(F, L_HIP, R_HIP)[0] - P(F, trail["an"])[0]) / span if abs(span) > 1 else np.nan
        m["finish_weight_on_lead_pct"] = None if np.isnan(pos) else round(100 * float(np.clip(pos, 0, 1.2)), 0)
    return m


# ------------------------------------------------------------------ Bewertung
def judge(m) -> list[tuple[str, str, str, str]]:
    """Liefert (Thema, Messwert, Bewertung ok/achtung/problem, Erklärung + Übung)."""
    out = []
    view = m["view"]
    t = m["tempo"]
    if t["ratio"]:
        r = t["ratio"]
        lvl = "ok" if 2.5 <= r <= 3.6 else "achtung" if 2.0 <= r <= 4.5 else "problem"
        txt = ("Tourspieler liegen meist bei etwa 3:1 (Rückschwung dreimal so lang wie der Abschwung)."
               + (" Dein Rückschwung ist im Verhältnis kurz/hastig - zähle beim Üben '1-2-3' hoch und '1' runter."
                  if r < 2.5 else " Der Abschwung wirkt im Verhältnis langsam - eventuell bremst du vor dem Ball ab."
                  if r > 3.6 else ""))
        out.append(("Tempo", f"{r}:1 (Rückschwung {t['backswing_s']} s, Abschwung {t['downswing_s']} s)", lvl, txt))

    h = m["head"]
    if view == "face-on":
        sway = h["top"]["horizontal_pct"] * -h["direction_sign"]  # + = vom Ziel weg
        lvl = "ok" if abs(sway) <= 15 else "achtung" if abs(sway) <= 30 else "problem"
        out.append(("Kopf seitlich bis Top", f"{sway:+.0f} % Schulterbreite (+ = vom Ziel weg)", lvl,
                    "Etwas Bewegung weg vom Ziel ist normal (bis ca. 15 %). Deutlich mehr deutet auf Sway hin. "
                    "Übung: Kopf an einer Stange/Wand ausrichten und den Rückschwung drehen statt schieben."))
    v = h["impact"]["vertical_pct"]
    lvl = "ok" if abs(v) <= 8 else "achtung" if abs(v) <= 15 else "problem"
    out.append(("Kopfhöhe im Treffmoment", f"{v:+.0f} % (+ = höher als beim Ansprechen)", lvl,
                "Hebt sich der Kopf deutlich, richtest du dich meist auf (Toppen/Shanks). "
                "Senkt er sich stark, tauchst du ab (fette Schläge)."))

    if view == "dtl":
        s = m["spine_angle_deg"]
        loss = s["address"] - s["impact"]
        lvl = "ok" if loss <= 5 else "achtung" if loss <= 10 else "problem"
        out.append(("Vorneigung halten", f"Ansprechen {s['address']}° → Treffmoment {s['impact']}° (Verlust {loss:+.0f}°)",
                    lvl, "Bleibt die Vorneigung bis zum Treffmoment erhalten, ist der Schwung konstanter. "
                    "Ein Verlust von mehr als 5-10° nennt man Early Extension. Übung: Gesäß an einer Wand/"
                    "Stuhllehne halten und im Abschwung Kontakt behalten."))
        if not 25 <= s["address"] <= 50:
            out.append(("Vorneigung beim Ansprechen", f"{s['address']}°", "achtung",
                        "Üblich sind etwa 30-45° je nach Schläger. Zu aufrecht oder zu stark gebeugt erschwert die Drehung."))
        ee = m["hip_shift_pct"]["impact"]
        lvl = "ok" if ee <= 8 else "achtung" if ee <= 15 else "problem"
        out.append(("Hüfte Richtung Ball (Early Extension)", f"{ee:+.0f} % Rumpflänge", lvl,
                    "Bewegt sich die Hüfte im Abschwung zum Ball, fehlt Platz für die Arme - typische Folge: Pushes, Hooks, Shanks."))
    else:
        hs = m["hip_shift_pct"]
        lvl = "ok" if hs["top"] >= -15 else "achtung" if hs["top"] >= -30 else "problem"
        out.append(("Hüfte seitlich bis Top", f"{hs['top']:+.0f} % Schulterbreite (− = vom Ziel weg)", lvl,
                    "Die Hüfte soll sich im Rückschwung eher drehen als seitlich wegschieben (Sway)."))
        lvl = "ok" if hs["impact"] >= 5 else "achtung" if hs["impact"] >= -5 else "problem"
        out.append(("Gewichtsverlagerung zum Treffmoment", f"{hs['impact']:+.0f} % (+ = Richtung Ziel)", lvl,
                    "Im Treffmoment sollte die Hüfte vor der Ansprechposition (Richtung Ziel) sein. "
                    "Bleibt sie hinten, droht Hängenbleiben/Abheben ('Reverse Pivot')."))
        fw = m.get("finish_weight_on_lead_pct")
        if fw is not None:
            lvl = "ok" if fw >= 80 else "achtung" if fw >= 60 else "problem"
            out.append(("Finish-Balance", f"Hüfte bei {fw:.0f} % Richtung vorderer Fuß", lvl,
                        "Im Finish sollte fast das ganze Gewicht auf dem vorderen Fuß sein. Übung: Finish 3 Sekunden halten."))

    la = m["lead_arm_angle_top_deg"]
    lvl = "ok" if la >= 150 else "achtung" if la >= 130 else "problem"
    out.append(("Führender Arm am Top", f"{la:.0f}° (180° = gestreckt)", lvl,
                "Ein weitgehend gestreckter (nicht steifer) Führungsarm sorgt für Radius und konstanten Tiefpunkt."))

    kf = m["knee_flex_address_deg"]
    avg = (kf["lead"] + kf["trail"]) / 2
    lvl = "ok" if 140 <= avg <= 170 else "achtung"
    out.append(("Kniebeugung beim Ansprechen", f"{avg:.0f}° (180° = gestreckt)", lvl,
                "Leicht gebeugte Knie (etwa 150-165°) geben Stabilität; zu tief gebeugt blockiert die Drehung."))

    r = m.get("rotation_est_deg")
    if r and view == "dtl":
        out.append(("Schulterdrehung am Top (Schätzung)",
                    f"Schultern ≈{r['shoulder_turn_top']:.0f}°, Hüfte ≈{r['hip_turn_top']:.0f}°", "achtung",
                    "Aus Down-the-Line ist die Drehung per Pose-Erkennung kaum messbar (Tiefe wird nur geschätzt). "
                    "Für verlässliche Werte zusätzlich ein Face-On-Video aufnehmen."))
    elif r:
        lvl = "ok" if r["shoulder_turn_top"] >= 75 else "achtung" if r["shoulder_turn_top"] >= 60 else "problem"
        out.append(("Schulterdrehung am Top (Schätzung)",
                    f"Schultern ≈{r['shoulder_turn_top']:.0f}°, Hüfte ≈{r['hip_turn_top']:.0f}°, X-Faktor ≈{r['x_factor_top']:.0f}°",
                    lvl, "Richtwerte: Schultern ca. 80-100°, Hüfte ca. 35-50°. Die 3D-Schätzung aus einem einzelnen "
                    "Video ist ungenau (±15°) - als Trend über mehrere Schwünge betrachten."))
    return out


# ---------------------------------------------------------------- Ausgaben
def draw_pose(img, pts, vis, color=(0, 255, 160)):
    for a, b in SKELETON:
        if vis[a] > 0.3 and vis[b] > 0.3 and not np.isnan(pts[[a, b]]).any():
            cv2.line(img, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), color, 2, cv2.LINE_AA)
    for j in [0] + list(range(11, 33)):
        if vis[j] > 0.3 and not np.isnan(pts[j]).any():
            cv2.circle(img, tuple(int(v) for v in pts[j]), 3, (255, 255, 255), -1, cv2.LINE_AA)


def label(img, text, y, scale=0.7):
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def write_outputs(out, frames, px_raw, px, vis, fps, ph: Phases, m, findings):
    os.makedirs(out, exist_ok=True)
    h, w = frames[0].shape[:2]
    hands = (px[:, L_WR] + px[:, R_WR]) / 2
    phase_at = {getattr(ph, k): PHASE_NAMES[k] for k in PHASE_NAMES}

    # Annotiertes Video
    vw = cv2.VideoWriter(os.path.join(out, "annotated_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    current = "Vorbereitung"
    for i, fr in enumerate(frames):
        img = fr.copy()
        lo = max(ph.address, i - int(fps * 2))
        for k in range(lo + 1, i + 1):  # Handbahn
            cv2.line(img, tuple(int(v) for v in hands[k - 1]), tuple(int(v) for v in hands[k]),
                     (0, 200, 255), 2, cv2.LINE_AA)
        draw_pose(img, px_raw[i], vis[i])
        if i in phase_at:
            current = phase_at[i]
        elif i < ph.address:
            current = "Vorbereitung"
        elif i < ph.top:
            current = "Rückschwung"
        elif i < ph.impact:
            current = "Abschwung"
        elif i < ph.finish:
            current = "Durchschwung"
        else:
            current = "Finish"
        label(img, f"{current}  |  Frame {i}  |  {i / fps:.2f}s", 30)
        vw.write(img)
        if i in phase_at:  # Schlüsselbild einfrieren
            for _ in range(int(fps * 0.6)):
                vw.write(img)
    vw.release()
    raw = os.path.join(out, "annotated_raw.mp4")
    final = os.path.join(out, "annotated.mp4")
    if os.system(f'ffmpeg -y -loglevel error -i "{raw}" -c:v libx264 -pix_fmt yuv420p -movflags +faststart "{final}"') == 0:
        os.remove(raw)
    else:
        os.replace(raw, final)

    # Schlüsselbilder
    tiles = []
    for k in PHASE_NAMES:
        f = getattr(ph, k)
        img = frames[f].copy()
        draw_pose(img, px_raw[f], vis[f])
        img = cv2.resize(img, (int(w * 480 / h), 480))
        label(img, PHASE_NAMES[k], 30, 0.9)
        label(img, f"Wirbelsaeule {m['spine_angle_deg'][k]} Grad", 465, 0.6)
        tiles.append(img)
    cv2.imwrite(os.path.join(out, "keyframes.png"), np.hstack(tiles))

    # Verlaufskurven
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(len(frames)) / fps
    unit = np.linalg.norm(px[ph.address, L_SH] - px[ph.address, R_SH])
    speed = np.linalg.norm(np.gradient(hands, axis=0), axis=1) * fps / unit
    fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    ax[0].plot(t, -(hands[:, 1] - hands[ph.address, 1]) / unit, color="#2a7")
    ax[0].set_ylabel("Handhöhe\n(Schulterbr.)")
    ax[1].plot(t, speed, color="#d70")
    ax[1].set_ylabel("Handgeschw.\n(Schulterbr./s)")
    nose = px[:, NOSE] - px[ph.address, NOSE]
    ax[2].plot(t, 100 * nose[:, 0] / unit, label="horizontal")
    ax[2].plot(t, -100 * nose[:, 1] / unit, label="vertikal")
    ax[2].set_ylabel("Kopf (%)")
    ax[2].legend(loc="upper left", fontsize=8)
    ax[2].set_xlabel("Zeit (s)")
    for a in ax:
        for k in PHASE_NAMES:
            a.axvline(getattr(ph, k) / fps, color="#888", ls="--", lw=0.8)
        a.grid(alpha=0.3)
    for k in PHASE_NAMES:
        ax[0].text(getattr(ph, k) / fps, ax[0].get_ylim()[1], PHASE_NAMES[k], fontsize=8, ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "curves.png"), dpi=130)

    m["findings"] = [dict(topic=a, value=b, rating=c, advice=d) for a, b, c, d in findings]
    m["phase_notes"] = ph.notes
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(m, fh, ensure_ascii=False, indent=2)

    icon = {"ok": "✅", "achtung": "⚠️", "problem": "❌"}
    view_txt = "frontal (Face-On)" if m["view"] == "face-on" else "von hinten entlang der Ziellinie (Down-the-Line)"
    lines = [f"# Golf-Schwung-Analyse", "",
             f"- Perspektive: **{view_txt}**, {'Rechts' if m['hand'] == 'right' else 'Links'}händer",
             f"- Phasen (Frame): Ansprechen {ph.address}, Top {ph.top}, Treffmoment {ph.impact}, Finish {ph.finish} bei {fps:.0f} fps", ""]
    for n in ph.notes:
        lines.append(f"> ⚠️ {n}")
    lines += ["", "| | Thema | Messwert |", "|---|---|---|"]
    lines += [f"| {icon[c]} | {a} | {b} |" for a, b, c, d in findings]
    lines += ["", "## Erklärungen und Übungen", ""]
    order = {"problem": 0, "achtung": 1, "ok": 2}
    for a, b, c, d in sorted(findings, key=lambda x: order[x[2]]):
        lines.append(f"**{icon[c]} {a}** - {b}  \n{d}\n")
    lines += ["---", "*Gemessen per 2D-Pose-Erkennung aus einem einzelnen Video. Werte sind Richtwerte, "
              "keine Launch-Monitor-Daten. Schlägerkopf, Schlagfläche und Ballflug werden nicht erfasst.*"]
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------------ Main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--view", choices=["auto", "face-on", "dtl"], default="auto")
    ap.add_argument("--hand", choices=["right", "left"], default="right")
    ap.add_argument("--fps", type=float, help="echte Aufnahme-fps (z. B. 240 bei Zeitlupe)")
    ap.add_argument("--out", help="Ausgabeordner (Standard: <video>_analyse)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()

    if not os.path.exists(a.model):
        sys.exit(f"Modell fehlt: {a.model}\nHerunterladen: curl -L -o '{a.model}' {MODEL_URL}")
    out = a.out or os.path.splitext(a.video)[0] + "_analyse"

    print("Pose-Erkennung läuft ...")
    frames, px_raw, world_raw, vis, fps = run_pose(a.video, a.model, a.fps)
    found = (~np.isnan(px_raw[:, 0, 0])).mean()
    print(f"{len(frames)} Frames, Person erkannt in {100 * found:.0f} %")
    if found < 0.5:
        sys.exit("Person in zu wenigen Frames erkannt - ganzen Körper ins Bild, gutes Licht, ruhige Kamera.")
    win = max(1, int(round(fps / 60)) * 2 + 1)
    px = fill_and_smooth(px_raw, win)
    world = fill_and_smooth(world_raw, win)

    scale = float(np.nanmedian(np.linalg.norm(px[:, L_SH] - px[:, R_SH], axis=1))) or 1.0
    ph = detect_phases(px, fps, scale)
    view = detect_view(px[ph.address], world[ph.address]) if a.view == "auto" else a.view
    m = compute_metrics(px, world, ph, fps, view, a.hand)
    findings = judge(m)
    write_outputs(out, frames, px_raw, px, vis, fps, ph, m, findings)
    print(f"Fertig -> {out}")
    print(open(os.path.join(out, "report.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
