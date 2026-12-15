# CURVATURE — From a Cloud to a Black Hole

A 61-second vertical (1080×1920, 30 fps) science short about gravity as curved space, rendered with
Blender Cycles on GitHub Actions.

- `sim.py`: the story, timing, camera paths and physics (gas collapse, disk, planets, galaxy, black hole)
- `render.py`: builds the Blender scene, drives it frame by frame, then adds bloom, captions, labels and trails
- `audio.py`: synthesized soundtrack and sound effects
- `.github/workflows/render.yml`: splits the frames across 20 parallel jobs, joins them, adds audio and
  publishes `Curvature-v2.mp4` to the `output` branch

Fonts: Inter (SIL Open Font License, see `fonts/LICENSE-Inter.txt`).
