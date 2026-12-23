# Hints

Try first. Each topic has two levels: **Level 1** gives a direction, and **Level 2** is close to a spoiler.

---

### CFA layout
<details><summary>Level 1</summary>
The patches are coloured, and you know their reflectances.
</details>
<details><summary>Level 2</summary>
Inside the red patch (stay a few px away from its border), average each of the four 2×2 sites separately. The R site is clearly the brightest. Do the same on the blue patch to find B. The other two sites are G.
</details>

### Noise σ
<details><summary>Level 1</summary>
You need differences that contain noise but almost no scene. Remove hot pixels and interference first, or they will inflate your estimate.
</details>
<details><summary>Level 2</summary>
On each colour sub-lattice (every second pixel), compute `x − mean(4 sub-lattice neighbours)`. In smooth regions this is almost pure noise, with variance σ²·(1 + 1/4). Use a robust spread (MAD × 1.4826) so that edges do not dominate.
</details>

### Interference
<details><summary>Level 1</summary>
One sinusoid makes two sharp, symmetric peaks in |FFT|. But the Bayer mosaic also makes peaks, and striped objects make peaks too. Where does each one live, and what does it look like?
</details>
<details><summary>Level 2</summary>

- **Bayer:** the chroma carriers sit at (±0.5, 0), (0, ±0.5) and (±0.5, ±0.5).
- **Striped objects:** a striped coloured object appears near its true frequency *and* again in copies shifted by the carriers. It is also confined to one object, so its peak is broad.
- **Interference:** it was added *after* the CFA, so it appears once. Because it covers the whole image, its peak is very sharp, only a bin or two wide.

To use this: refine the peak below one bin by maximising |Σ x·e^(−2πi f·p)| over a small grid. Then least-squares fit a cos and a sin at that f and subtract them, on the raw data *before* demosaicing.
</details>

### Blur type and parameters
<details><summary>Level 1</summary>
The dot in the probe is almost an impulse, so its image is almost the PSF. The probe is neutral grey/white, so every CFA site sees the same light there and you need no demosaicing.
</details>
<details><summary>Level 2</summary>
The dot has a radius of 1 px, so it is not a perfect impulse. Model the window around it two ways:
- `disk(r=1) ⊛ Gaussian(σ)`
- `disk ⊛ line(L, θ)`, optionally `⊛ Gaussian(0.8)` for the anti-alias filter

Fit the sub-pixel centre, a gain and an offset by least squares for each candidate. Compare the best residual of each family, with a penalty for the extra parameters.

Without the probe: a motion blur has zero lines in its spectrum spaced 1/L apart along the motion direction.
</details>

### Aliasing
<details><summary>Level 1</summary>
Find where the zone plate's local frequency crosses Nyquist. Beyond that radius, a properly filtered camera sees almost flat grey.
</details>
<details><summary>Level 2</summary>
The local frequency is 1.6·r/26 cycles/px, so it reaches 0.5 at r ≈ 8 px. In an annulus such as 11 < r < 20, any variance above the noise variance is content that folded over. Remove interference and hot pixels first, because interference adds variance too. Tune one threshold on train.
</details>

### Light direction
<details><summary>Level 1</summary>
Lambertian shading: I = albedo · (E · max(0, n·L) + ambient), and you know the normal n at every point of the ball.
</details>
<details><summary>Level 2</summary>
Solve `I ≈ n·v + b` by linear least squares, using only lit pixels (where n·v > 0). Iterate a couple of times, then take L = v/|v|. Stay inside r < 0.75·R so the blurred rim does not bias the fit.
</details>

### Restoration
<details><summary>Level 1</summary>
Order matters: hot pixels, then interference, then demosaicing, then deconvolution. Read the target definition again: the target is *not* perfectly sharp.
</details>
<details><summary>Level 2</summary>
Wiener-style filter: `W = G₀.₈ · H* / (|H|² + K)`, where H is your estimated blur and G₀.₈ is the target's own anti-alias blur. Let K scale with σ²: try K ≈ 30–100·σ². When the camera skipped the anti-alias filter and the blur is small, the observed image is *sharper* than the target, and the right "deconvolution" is actually a blur. After that, the next big gain is a better demosaic than bilinear.
</details>

### Edges
<details><summary>Level 1</summary>
Run Canny on your *restored* image, and choose σ with the noise level in mind. Thick edges lose precision because matching is one-to-one.
</details>
<details><summary>Level 2</summary>
Use non-max suppression to get 1-px edges and hysteresis to keep contours connected. Stripes are the main source of false positives: they are periodic, have one orientation, and occupy a narrow frequency band. Find a way to suppress them without blurring the real boundaries. The probe square, the probe dot, the ball and the zone-plate disc all count as boundaries.
</details>
