# Spoof Detector

Multi-signal face anti-spoofing engine that produces session-level verdicts by
accumulating evidence across 5 seconds to 3 hours. It ships 13 analyzers per frame,
fuses their scores into a seven-category classification, and feeds the result into a
session engine that keeps a "guilty until proven innocent" liveness proof score.

Originally extracted from the [FIVUCSAS](https://github.com/Rollingcat-Software/FIVUCSAS)
biometric-authentication platform's R&D track and maintained as a standalone repository
so it can be reused, evaluated and cited independently.

## Motivation

Presentation attacks on face authentication are not limited to printed photos: replayed
videos on a phone screen, 3D masks, heavy makeup, AR filters and virtual-camera injection
all reach the same recognition endpoint. A single frame carries too little evidence to
separate them reliably, so this engine accumulates per-frame signals over a whole session
and makes the session verdict peak-sensitive, so one sustained spoof burst cannot be
diluted by a real-face tail. The engine is intended both as a research vehicle and as a
drop-in companion to a face-recognition pipeline.

## What it does

Per frame the pipeline runs 13 analyzers in three layers:

- **Pixel forensics** - MiniFASNet, screen flicker, device boundary, screen replay.
- **Behavioural signals** - micro-tremor, landmark variance, blink (EAR), temporal, rPPG.
- **Environment** - background grid, AR filter, texture, moire.

Scores route into a multi-class fuser that produces probabilities for seven categories:
real, static image, video replay, 3D mask, heavy makeup, AR filter, and deepfake
injection. The session engine combines the per-frame classification with a liveness
proof score built from blinks, motion, rotation and expression, and reports incidents
such as spoof bursts, a frozen face, and MiniFASNet instability. The fuser weights in
`src/infrastructure/fusion/multi_class_fuser.py` are heuristic, not swept or optimised.

## Evaluation

The paper's headline evaluation is zero-shot cross-dataset testing of the off-the-shelf
UniFace MiniFASNet model on public datasets. Every number below is backed by a committed
CSV under `paper/figures/` (CSV point estimates).

| Dataset | Pipeline | ACER | AUC | N |
|---------|----------|-----:|----:|--:|
| CASIA-FASD test | `minifasnet_only` | 12.67% | 0.9454 | 2,408 |
| CASIA-FASD test | `hybrid` | 13.70% | 0.9139 | 2,408 |
| CelebA-Spoof eval | `minifasnet_only` | 28.67% | 0.7820 | 2,611 |
| CelebA-Spoof eval | `hybrid` | 30.73% | 0.7245 | 2,611 |

The paper reports that the single-model `minifasnet_only` baseline outperforms the
multi-analyzer `hybrid` pipeline on both zero-shot public datasets at 95% confidence
(§7.1/§8.1); on still images the hybrid pipeline reduces to `image_only`. The in-house
replay sub-protocol (N=100) is retained as a synthetic-attack transparency block (hybrid
ACER 12.67%, AUC 0.9264 in `paper/figures/results_in_house_replay_n100_hybrid.csv`).
Unreproducible in-house tables are withdrawn and documented in
`paper/figures/WITHDRAWN_in_house_synthetic_results.md`; do not cite them.

## Quick start

```bash
# 1. Clone and install
git clone https://github.com/Rollingcat-Software/spoof-detector.git
cd spoof-detector
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install pytest

# 2. Single-image diagnostic (no webcam needed)
python tools/diagnose.py --image path/to/face.jpg

# 3. Live camera demo (needs a working webcam)
python main.py
#   q / ESC = quit, d = detail panel, s = save frame, h = help

# 4. Unit tests (no camera, no model download)
pytest tests/ -v
```

The MiniFASNet ONNX weights are downloaded automatically on first use. `pyproject.toml`
keeps `numpy` and `opencv-python` as the only mandatory dependencies; MediaPipe, UniFace,
ONNX Runtime, scikit-image and the other full-engine dependencies live in the `full`
extra.

## Architecture

```
Session Engine (5 s - 3 hr)
  - "guilty until proven innocent" liveness prover
  - accumulates per-frame evidence + liveness proof score
  - detects incidents (spoof bursts, frozen face, MiniFASNet instability)
  - peak-sensitive verdict (worst window prevents dilution)

Pipeline (per frame)
  - MediaPipe face detection and 478-point FaceLandmarker
  - IoU multi-face tracking
  - 13 analyzers in three layers (pixel forensics / behavioural / environment)
  - MultiClassFuser -> 7-category probabilities
  - LivenessProver -> proof score
```

## Repository layout

```
spoof-detector/
  main.py                    Live-camera entry point (OpenCV GUI)
  config.yaml                Analyzer toggles and fuser weights
  src/                       Python engine (domain, application, infrastructure,
                             presentation, gates, fusion, pipeline, metrics)
  tests/                     Unit tests
  tools/                     Operator scripts (diagnose, benchmark, test protocol, ...)
  paper/                     Manuscript sections and result artefacts
  research/                  Read-only consolidation of FIVUCSAS liveness research
  from_biometric_processor/  Mirrors of liveness modules deployed in biometric-processor
  web/                       TypeScript port, including the amispoof browser tester
```

`research/` collects the FIVUCSAS liveness and anti-spoof research branches as
read-only reference material. `from_biometric_processor/` mirrors 28 modules that also
ship in the production `biometric-processor` service; those files must be edited
upstream and re-synced, never edited in this repository.

## Browser port

`web/` is the TypeScript port, packaged as `@rollingcat/spoof-detector` in
`web/package.json`. `web/README.md` notes that the npm package is not yet published, so
the current consumption path is source from this repository. The port mirrors the
domain, fusion and session-engine modules and runs inference with `onnxruntime-web` and
`@mediapipe/tasks-vision`.

`web/amispoof/` is a static browser tester that runs entirely client-side with no server
GPU and no frames uploaded. It exposes 23 analyzers, face-usability gates, a passive
liveness-proof score, per-category P(spoof), session counters, an incident ledger, and a
JSON session-report download. The workflow
`.github/workflows/deploy-amispoof-hetzner.yml` deploys the bundle to
https://amispoof.fivucsas.com/.

## Authors

Maintained by Rollingcat Software. Core extraction and maintenance: Ahmet Abdullah
Gultekin. Ported algorithm modules and browser-port contributions: Aysenur. Research
co-author: Ayşe Gülsüm Eren. See [`AUTHORS.md`](AUTHORS.md) for the full attribution.

## Paper and issues

The manuscript lives in `paper/` and is a working draft, not a submission-ready
document (see `paper/README.md`). Open work is tracked in
[GitHub issues](https://github.com/Rollingcat-Software/spoof-detector/issues).

## License

MIT - see [`LICENSE`](LICENSE).
