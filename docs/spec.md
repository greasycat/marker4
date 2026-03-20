# marker4 — Robust 4-Bit Visual Marker Specification

## Overview

`marker4` defines a **low-density, high-robustness visual marker** that encodes **4 bits of data** in a format optimized for:

* Very low resolution capture
* Optical blur
* Poor printing conditions
* Perspective distortion

The design prioritizes **reliability over capacity**, using large logical cells, strong borders, and fixed reference patterns.

---

## Design Goals

* Decode reliably at **~3–5 pixels per cell**
* Survive blur, compression, and noise
* Allow fast detection via simple vision pipelines
* Minimize false positives
* Require minimal calibration

---

## Marker Structure

### Logical Grid

The marker is a **5×5 binary grid**:

* Outer ring: **solid black border**
* Inner 3×3: payload + fixed reference cells

```
+---+---+---+---+---+
| B | B | B | B | B |
+---+---+---+---+---+
| B | O | b0| R | B |
+---+---+---+---+---+
| B | b1| C | b2| B |
+---+---+---+---+---+
| B | R | b3| R | B |
+---+---+---+---+---+
| B | B | B | B | B |
+---+---+---+---+---+
```

### Cell Definitions

| Symbol | Meaning          | Value  |
| ------ | ---------------- | ------ |
| B      | Border           | 1      |
| O      | Orientation cell | 1      |
| C      | Center anchor    | 1      |
| R      | Reference cell   | 0      |
| b0–b3  | Data bits        | 0 or 1 |

Binary encoding:

* **Black = 1**
* **White = 0**

---

## Data Encoding

### Bit Mapping

| Bit | Position        |
| --- | --------------- |
| b0  | (1,2) top-mid   |
| b1  | (2,1) mid-left  |
| b2  | (2,3) mid-right |
| b3  | (3,2) bot-mid   |

Coordinates are relative to the **inner 3×3 grid**.

### Value Encoding

* Input: integer `0–15`
* Output: 4-bit binary
* Bit order:

  * `b0` = most significant bit
  * `b3` = least significant bit

Example:

```
value = 10 → 1010

b0 = 1
b1 = 0
b2 = 1
b3 = 0
```

---

## Fixed Pattern (Inner 3×3)

```
+---+---+---+
| O | b0| R |
+---+---+---+
| b1| C | b2|
+---+---+---+
| R | b3| R |
+---+---+---+
```

Fixed constraints:

* O = black
* C = black
* R = white (3 positions)

This pattern is **asymmetric**, enabling rotation detection.

---

## Quiet Zone

A **white margin** around the marker is required.

### Rules

* Minimum: **1 cell width**
* Recommended: **2 cells**

Purpose:

* Improve segmentation
* Prevent interference from nearby graphics

---

## Physical Rendering

### Recommended Dimensions

| Parameter   | Value    |
| ----------- | -------- |
| Cell size   | 3–5 mm   |
| Marker size | 15–25 mm |
| Quiet zone  | ≥ 1 cell |

For harsh environments:

* Use **6–8 mm cells**

### Rendering Rules

* Pure black (#000000) and white (#FFFFFF)
* No anti-aliasing
* Square geometry only
* Prefer vector output (SVG)

---

## Encoding Algorithm

### Input

* Integer `value ∈ [0,15]`

### Steps

1. Convert to 4-bit binary
2. Initialize 5×5 matrix
3. Fill border with `1`
4. Set fixed cells:

   * O = 1
   * C = 1
   * R = 0
5. Insert bits at defined positions

### Output

* `5×5 uint8 matrix`
* Values ∈ {0,1}

---

## Detection Pipeline

### Overview

1. Grayscale conversion
2. Thresholding (Otsu or adaptive)
3. Contour detection
4. Quadrilateral filtering
5. Perspective warp
6. Grid sampling
7. Decode

---

### Candidate Detection

Filter contours by:

* Minimum area
* Convex quadrilateral shape
* Aspect ratio ≈ 1
* Border darkness

---

### Perspective Normalization

Warp candidate to square:

* Suggested size: **200×200 px**
* Maintain consistent orientation order

---

## Cell Sampling

### Method

1. Divide warped image into 5×5 grid
2. For each cell:

   * Ignore outer margins (~20%)
   * Sample center region
   * Compute mean intensity

### Output

* 5×5 float matrix (brightness values)

---

## Thresholding

Use known cells to compute threshold:

* Known black:

  * border
  * O
  * C
* Known white:

  * R cells

```
threshold = (mean_black + mean_white) / 2
```

Convert sampled grid → binary grid

---

## Rotation Handling

Test all 4 rotations:

For each:

* Compare fixed cells to expected values
* Count mismatches

Select:

* Rotation with **lowest mismatch**

Reject if mismatch > threshold (recommended ≤1)

---

## Decoding

After correct rotation:

Extract bits:

```
b0 = grid[1][2]
b1 = grid[2][1]
b2 = grid[2][3]
b3 = grid[3][2]
```

Compute:

```
value = (b0 << 3) | (b1 << 2) | (b2 << 1) | b3
```

---

## Validation Rules

A marker is valid if:

* Border is predominantly black
* Fixed cells match expected pattern
* Shape is square-like
* Threshold separation is sufficient

---

## Confidence Score

Combine:

* Fixed cell agreement
* Border consistency
* Distance from threshold
* (optional) codeword distance

Normalize to `[0,1]`

---

## Robust Mode (Optional)

Use constrained codebook:

```
0000
0011
0101
0110
1001
1010
1100
1111
```

### Decoding

* Compute Hamming distance to all valid codewords
* Choose nearest
* Reject if distance > 1

---

## Simulation (Testing)

Apply degradations:

* Gaussian blur
* Downsampling
* JPEG compression
* Noise
* Perspective warp
* Lighting gradients

Goal:

* Measure decode success rate

---

## CLI Interface

### Commands

```
marker4 encode <value> --png out.png --svg out.svg
marker4 decode <image>
marker4 simulate <image>
marker4 benchmark
```

---

## Test Plan

### Unit Tests

* Encoding correctness
* Bit placement
* Fixed pattern integrity

### Roundtrip

* Encode → render → decode

### Rotation

* All 4 orientations

### Degradation

* Blur sweeps
* Resolution sweeps
* Noise injection

### Negative Tests

* Random patterns
* Partial markers
* Non-square shapes

---

## Performance Targets

| Condition              | Target   |
| ---------------------- | -------- |
| Pixels per cell        | ≥ 3      |
| Detection success rate | ≥ 95%    |
| False positives        | very low |

---

## Rationale

Key design decisions:

* **Low density grid** → survives blur
* **Thick black border** → easy detection
* **Fixed asymmetric pattern** → rotation recovery
* **Large cells** → robust sampling
* **Reference cells** → adaptive thresholding

This follows principles used in fiducial systems like ArUco and AprilTag, but simplified for minimal payload.

---

## Future Extensions

* 4×4 payload (8+ bits)
* Error correction (Hamming codes)
* Multi-marker detection
* Color variants
* Temporal redundancy (video)

---

## Summary

`marker4` is a minimal, robust alternative to QR codes for encoding a few bits under extremely poor imaging conditions.

It trades capacity for **maximum readability**, making it suitable for:

* Low-end cameras
* Long-distance detection
* Harsh environments
* Embedded vision systems

---

