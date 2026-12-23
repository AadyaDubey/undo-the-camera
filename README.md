# Undo the Camera

**A classical computer-vision challenge for revising lectures 1–8 of NPTEL *Deep Learning for Computer Vision* (Prof. Vineeth N Balasubramanian, IIT Hyderabad).**

This is an unofficial practice challenge, not affiliated with NPTEL or IIT Hyderabad.

**Status:** the problem, the data, the scorer and a baseline are released. The generator (the exact camera model), the test answers and the reference solution will be released later.

The scope is the first 8 videos of the course's YouTube list:
- Week 1: course introduction, history, image formation, image representation, linear filtering/correlation/convolution, the image in the frequency domain, image sampling.
- Week 2: edge detection.

Nothing taught after edge detection is allowed (see [Rules](#rules)).

![overview](docs/overview.png)

---

## The story

A cheap camera photographed the same kind of test scene hundreds of times. Each time, the firmware used different hidden settings, and some settings are bugs. You get only the raw sensor file. You have three jobs:

| Track | Job | Weight |
|---|---|---|
| **A. Forensics** | Work out what the camera did to this image. | 30% |
| **B. Restore** | Recover the image an ideal camera would have taken. | 40% |
| **C. Edges** | Find the true object boundaries. | 30% |

The tracks share the same images but are scored separately, so you can do them in any order.

---

## The scene (the same layout in every image)

Coordinates are in output pixels: `x` is the column and `y` is the row, with the origin at the top-left corner of the image. Pixel `(row i, col j)` sits at about `x = j + 0.5`, `y = i + 0.5`. The camera's sampling phase shifts this by up to about ±0.35 px from image to image, so treat the fixed positions below as accurate to about ±0.5 px and fit sub-pixel positions where it matters.

| Item | Where | What it is |
|---|---|---|
| Calibration patches | Four 14×14 squares with top-left corners at x = 6, 24, 42, 60 and y = 6 | Linear RGB reflectance: red (0.70, 0.10, 0.10), green (0.10, 0.60, 0.10), blue (0.10, 0.10, 0.70), grey (0.50, 0.50, 0.50) |
| PSF probe | Dark square from x 80–112, y 1–33 (reflectance 0.03) | White dot (reflectance 1.0) of radius 1.0 px, centred at (96, 17) |
| Grey ball | Centre (160, 34), radius 22 | Matte (Lambertian) sphere, albedo 0.8 |
| Zone plate | Centre (160, 158), radius 26 | Grey reflectance `0.5 + 0.4·cos(π·1.6·r²/26)`, so the local frequency is `1.6·r/26` cycles/px |
| Background | Everywhere else | Smooth colour gradient |
| Objects | Random | 5–9 polygons and ellipses. Each is flat-coloured or has sinusoidal stripes, and some stripes are finer than the pixel grid can hold. They can overlap each other, but the items above are always on top. |

**Lighting.** One distant white light comes from an unknown direction, with elevation between 25° and 75°, plus a constant ambient term. Everything except the ball is flat and faces the camera. Light intensity and ambient level are the same in every image. Their values are not given, so calibrate them yourself.

---

## The camera

The camera applies these steps in order. Every parameter is unknown and changes per image.

1. **Optics.** Either a Gaussian lens blur or a straight-line motion blur. The motion blur is 3–12 px long, in any direction.
2. **Internal resize.** The image is shrunk by a small integer factor. Correct firmware first blurs it with a Gaussian anti-alias filter (σ = 0.8 output px) and then keeps every n-th pixel. A firmware bug skips the filter in about half the images.
3. **Colour filter array.** A Bayer mosaic, one of `RGGB`, `BGGR`, `GRBG`, `GBRG`. The letters give the 2×2 tile read row by row from the top-left pixel `(0,0)`, so `RGGB` means (0,0)=R, (0,1)=G, (1,0)=G, (1,1)=B.
4. **Sensor noise.** Gaussian with one σ for all pixels, between 0.004 and 0.035 in linear units. A few hot pixels are stuck at the maximum value.
5. **Electrical interference.** In about half the images, a single 2-D sinusoid is added to the raw values.
6. **10-bit ADC.** `raw = round(64 + 959 · linear)`, clipped to [0, 1023]. The black level is 64 and the white level is 1023. Values below the black level are kept down to 0.

---

## Data

```
data/train/<id>.npz   raw (uint16, 192x192), target (float16, 192x192x3), edges (bool, 192x192)
data/train/labels.csv Track A answers for the 160 training images
data/test/<id>.npz    raw only (240 images)
```

```python
import numpy as np
d = np.load("data/train/tr_0000.npz")
lin = (d["raw"].astype(float) - 64) / 959        # linear units: 0 = black, 1 = white
```

Test scores are reported on two subsets. The **public** subset has 80 images and the **private** subset has 160. Tune on train. Treat public as your leaderboard and private as the final result.

---

## Track A: Forensics (30%)

Write one row per image to `forensics.csv`:

| Column | Meaning | Scored as |
|---|---|---|
| `cfa` | `RGGB` / `BGGR` / `GRBG` / `GBRG` | Balanced accuracy, rescaled so a constant guess scores 0 |
| `blur_type` | `gaussian` or `motion` | A wrong type gives 0 for the blur score |
| `blur_sigma` | For `gaussian` only: the **total** Gaussian σ before sampling (lens and anti-alias filter combined), in output px | 1 if exact, falling linearly to 0 at a factor of 2 off |
| `motion_len`, `motion_angle` | For `motion` only: the length in px, and the direction θ in degrees in [0, 180). θ is measured from +x (right) towards +y (down), so 0° is horizontal and 90° is vertical. | Half for length (factor-of-2 rule), half for angle (linear to 0 at 20° off) |
| `aliased` | 1 if real aliasing happened: the RMS of the above-Nyquist content that folded over during the resize, measured inside the zone plate (r < 24 px), is greater than 0.01 | Balanced accuracy, rescaled |
| `interference` | 0 or 1 | Half for detection (balanced accuracy, rescaled) |
| `fx`, `fy` | The interference frequency in cycles/px along x (columns) and y (rows). (fx, fy) and (−fx, −fy) are the same wave, so either is accepted. | The other half: linear to 0 at 0.015 cycles/px off |
| `noise_sigma` | Sensor noise σ in linear units | Factor-of-2 rule |
| `light_az`, `light_el` | Light direction `L = (cos el·cos az, cos el·sin az, sin el)`, with x right, y down and z towards the camera. Both in degrees. | Angle between the true and your L: linear to 0 at 20° |

Track A score = 100 × the mean of the six components (cfa, blur, aliased, interference, noise, light).

## Track B: Restore (40%)

Submit `restore`, a float array of shape 192×192×3. It is compared with the **ideal camera** image:
- the same scene;
- no lens or motion blur;
- the correct anti-alias filter (Gaussian σ = 0.8 px) before the resize;
- full RGB at every pixel, with no CFA;
- no noise, no interference and no quantisation;
- linear units (0 = black level, 1 = white level, no gamma).

The metric is PSNR on values clipped to [0, 1], ignoring a 4-px border. Score = `100 · clip((PSNR − 22) / 16, 0, 1)`, so 22 dB scores 0 and 38 dB scores 100.

## Track C: Edges (30%)

Submit `edges`, a bool array of shape 192×192 that is True on **object boundaries**. A boundary is where one object meets another, including the background, the patches, the probe square, the probe dot, the ball and the zone-plate disc. These are **not** boundaries: stripes, shading, zone-plate rings, noise.

The ground truth is 1 px wide: a pixel counts if its object label differs from its right or lower neighbour. The metric is boundary F1 with one-to-one matching within 2 px, ignoring a 4-px border. Thick edges therefore lose precision. Score = 100 × mean F1.

**Final score = 0.3·A + 0.4·B + 0.3·C**

---

## Submission and scoring

A submission is a folder containing `forensics.csv` and one `<id>.npz` per image, each with the keys `restore` and `edges`. A missing image scores 0. Run:

```bash
.venv/bin/python baseline.py --split train --out submissions/baseline_train   # example submission
.venv/bin/python score.py    --split train --sub submissions/baseline_train   # score on train
.venv/bin/python score.py    --split test  --sub submissions/my_test          # public + private
```

Setup (Python 3.9+): `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`. Scoring on train works right away. Scoring on test needs the test answers, which come out with the solutions; until then, keep your test submission and score it once they are released.

## Leaderboard

| Entry | Public | Private | Notes |
|---|---|---|---|
| `baseline.py` | 13.3 | 13.5 | Assumes RGGB, bilinear demosaic, Sobel + threshold, constant guesses |
| Organiser reference | 77.0 | 78.0 | Uses only lecture 1–8 tools. The code comes out with the solutions. |
| **You** | | | |

Beat 78. A score of 100 is the cap of the scale, not a known ceiling.

---

## Rules

The point of this challenge is revision, so the rules force you to write the lecture material yourself.

- **Allowed:** numpy (including `numpy.fft`), matplotlib for looking at things, Pillow for saving pictures. Write your own convolution, Gaussian kernels, demosaicing, Fourier-domain filters, Canny and so on.
- **Not allowed:**
  - OpenCV, scikit-image, `scipy.ndimage`, `scipy.signal`;
  - any machine-learning library or pretrained model;
  - anything taught **after** edge detection: corner/blob detectors, scale space and image pyramids, SIFT/HOG/LBP, Hough, RANSAC, segmentation algorithms, neural networks.
- **Using train labels:** you may use them to check your estimators and to tune a few constants or thresholds by hand or by grid search. Fitted classifiers or regressors count as ML and are not allowed.
- **Honour system:** the generator (the exact camera model), the test answers and the reference solution will be published later in `_organizer/`. When they are out, finish your own attempt before you open that folder.

---

## What each lecture is used for

| Lecture | Where it is used |
|---|---|
| L1 Course introduction | The whole task is the "image to representation to processing" pipeline, run backwards |
| L2 History | The early-vision goal of recovering scene properties (here, lighting) from pixels |
| L3 Image formation | Lambertian shading (light direction), Bayer CFA, sensor noise, black and white level, hot pixels |
| L4 Image representation | Raw counts vs linear vs display values, bit depth, point operations, quantisation |
| L5 Filtering, correlation, convolution | Correlation vs convolution, impulse response (the probe dot is one), box and Gaussian kernels, separability, padding. Here: the PSF, Gaussian vs motion kernels, demosaicing as a convolution |
| L6 Frequency domain | Fourier transform, magnitude and phase, convolution theorem, low- and high-pass filters. Here: the interference peak, the Bayer chroma carriers, the zeros of a motion blur, and the basis for deblurring |
| L7 Image sampling | Nyquist, aliasing and the anti-alias filter, the zone plate, interpolation, sub-pixel positions |
| L8 Edge detection | Derivative of Gaussian, gradient magnitude and orientation, non-max suppression, hysteresis, noise vs scale, stripes vs real boundaries |

### Checked against the slides

Every concept in this table is on the official slides of lectures 3–8. They were checked on 2026-12-24 against the course's slide PDFs on GitHub (DL4CV-NPTEL/Deep-Learning-For-Computer-Vision). Three tools you will need are **not** on the slides. Build them yourself from what is:

- **Deblurring (inverse or Wiener filter).** Run the convolution theorem (L6) backwards.
- **Removing the interference.** Find its peak in |FFT| (L6), then subtract that sinusoid or zero the peak.
- **Hot pixels.** The slides teach only linear filters (L5). A median filter, or a check against a smoothed neighbourhood, is your own addition.

Fitting models by least squares (for the light, the PSF and the interference) is ordinary maths, not lecture content.

## Viva questions (optional, not scored)

Answer each in 3–5 lines in a `WRITEUP.md`, using your own images as evidence.

1. Blur can be partly undone. Why can aliasing never be undone after the fact? Show it on the zone plate.
2. Why does the label use the *total* Gaussian σ and not the lens σ? Prove it with the convolution theorem.
3. Where are the zeros in the spectrum of a length-L motion blur? How could they give you L and θ without the probe?
4. Why should interference be removed *before* demosaicing? How did you tell its peak apart from the Bayer chroma peaks and from striped objects?
5. What does your Wiener filter do as K → 0 and as K → ∞? How did you pick K?
6. What does Canny's σ trade off here, and why do striped objects hurt precision?
7. A flat grey patch gives the light's elevation (once you know the intensity). Why does it never give the azimuth, when the ball gives both?

## Suggested path (three sittings)

1. **Warm-up:** load the data, subtract the black level, find the CFA from the patches, demosaic, estimate noise. This already lifts Track B well above the baseline.
2. **Fourier sitting:** interference (detect, locate, notch), aliasing (zone plate) and blur (probe, spectrum).
3. **Finish:** Wiener restore, Canny edges, light direction, then the viva.

Stuck? Open `HINTS.md`. Each hint is in two levels, and level 2 is close to a spoiler.
