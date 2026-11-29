# Golf-Schwung-Analyse

Analysiert ein Schwungvideo per Pose-Erkennung (MediaPipe) und erstellt einen Bericht auf Deutsch.

## Einrichtung
```bash
pip install -r requirements.txt
mkdir -p models && curl -L -o models/pose_landmarker_heavy.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
```
Unter Linux ohne Grafik zusätzlich: `apt-get install libegl1 libgles2`.

## Nutzung
```bash
python analyze_swing.py mein_schwung.mp4 --view auto --hand right
```
Optionen: `--view face-on|dtl` (sonst automatisch), `--hand left` für Linkshänder,
`--fps 240` wenn das Video Zeitlupe ist (sonst stimmen die Sekunden, das Tempo-Verhältnis bleibt richtig).

## Was gemessen wird
- Schwungphasen: Ansprechen, Top, Treffmoment, Finish (aus der Handbahn)
- Tempo (Rückschwung : Abschwung, Ziel ≈ 3:1)
- Kopfbewegung seitlich und in der Höhe
- Vorneigung / Early Extension (Down-the-Line)
- Hüft-Sway und Gewichtsverlagerung, Finish-Balance (Face-On)
- Führender Arm am Top, Kniebeugung
- Schulter-/Hüftdrehung und X-Faktor (grobe 3D-Schätzung)

## Gute Aufnahmen
- Stativ auf Hüfthöhe, ganzer Körper plus Schläger im Bild, Querformat oder Hochformat
- **Face-On**: Kamera frontal auf Brust, im rechten Winkel zur Ziellinie
- **Down-the-Line**: Kamera hinter den Händen, entlang der Ziellinie
- Gutes Licht, enge Kleidung hilft, 60 fps oder mehr
- Video etwa 1 s vor dem Rückschwung starten und nach dem Finish beenden

Ergebnis im Ordner `<video>_analyse/`: `annotated.mp4`, `keyframes.png`, `curves.png`, `metrics.json`, `report.md`.
