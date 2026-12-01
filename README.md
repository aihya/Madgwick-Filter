# Madgwick Filter

A from-scratch Python implementation of the **Madgwick orientation filter**. It estimates a sensor's 3D orientation, as a quaternion, from a gyroscope and an accelerometer (IMU, 6-axis), optionally with a magnetometer (MARG, 9-axis). Everything is built by hand with the standard library only, quaternion algebra and magnetometer calibration included, and checked against the reference orientations of real recordings.

## How it works

The filter estimates the rotation `q` between the sensor frame, where the readings are taken, and a fixed Earth frame, where gravity and north are known. In the filter's Earth frame, x points to magnetic north, y to the west and z up.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/frames_dark.png">
  <img alt="Diagram: a fixed Earth frame with gravity pointing down and the magnetic field pointing north and downward, next to a rotated sensor frame. The rotation between the two frames is the orientation q that the filter estimates." src="docs/images/frames_light.png">
</picture>

At each sample:

1. **Predict:** integrate the gyroscope, `q̇ω = ½ q ⊗ (0, ω)`. This is accurate over short periods but drifts.
2. **Correct:** take one gradient-descent step, `∇f = Jᵀf`, that aligns the measured gravity (and, in MARG mode, the magnetic field) with the Earth frame.
3. **Fuse:** combine both with a single gain `β`, `q̇ = q̇ω − β · ∇f / ‖∇f‖`, integrate over `dt` and normalize.

```mermaid
flowchart LR
    Q0(["Previous orientation q"])
    G["Gyroscope ω<br/>(minus the estimated bias)"] --> P["1 · Predict<br/>q̇ω = ½ q ⊗ (0, ω)"]
    Q0 --> P
    Q0 --> C
    A["Accelerometer a"] --> C["2 · Correct<br/>one gradient-descent step<br/>on the alignment error f"]
    M["Magnetometer m<br/>calibrated, disturbed readings skipped<br/>(MARG mode only)"] -.-> C
    P --> F["3 · Fuse<br/>q̇ = q̇ω − β · ∇f / ‖∇f‖"]
    C --> F
    F --> I["Integrate and normalize<br/>q ← q + q̇ · dt"]
    I --> Q1(["New orientation q"])
```

Details, with the equation numbers of Madgwick's 2010 report:

| Part | What the code does | Where |
|---|---|---|
| Gravity error | `f_g = q* ⊗ (0, 0, 0, 1) ⊗ q − â`, Jacobian `J_g` (eq. 25–26). The accelerometer reads "up" at rest: it measures the push against gravity. | `gravity_directions`, `gravity_jacobian` |
| Magnetic error | `f_b = q* ⊗ b ⊗ q − m̂`, Jacobian `J_b` (eq. 29–32) | `magnetic_directions`, `magnetic_jacobian` |
| Magnetic distortion | The reference field `b = (0, bx, 0, bz)` is rebuilt from each reading: rotated into the Earth frame, its horizontal part folded onto x (eq. 45–46). Only the dip is kept, so the heading can't be pulled off by a local field. | `magnetic_reference` |
| Magnetometer calibration | Hard-iron offset and soft-iron matrix from a robust ellipsoid fit; readings whose strength is more than 15% off the usual field are skipped for that sample (6-axis update). | `calibration.py` |
| Gyroscope bias | `ω_ε = 2 q* ⊗ ∇f/‖∇f‖`, `bias += ζ · ω_ε · dt`, subtracted from every reading (eq. 47–49). Optionally updated only at rest. Off by default (`ζ = 0`). | `approximate`, `at_rest` |
| Missing data | No accelerometer, or an all-zero reading: gyroscope only. No magnetometer, or an all-zero reading: 6-axis update. | `approximate` |

## Current state

```mermaid
flowchart LR
    D[("data/*.csv<br/>Kaggle recordings<br/>✅")] --> L["load_data.py<br/>parse, convert units, dt<br/>✅"]
    L --> R["run.py<br/>run and compare with the reference<br/>✅"]
    subgraph core [Filter core]
        Q["quaternion.py<br/>quaternion algebra<br/>✅"] --> MW["madgwick.py<br/>Madgwick filter, IMU and MARG<br/>✅"]
        CAL["calibration.py<br/>magnetometer calibration<br/>✅"] --> MW
        FB["filter.py<br/>common filter interface<br/>⏳ stub"] -.-> MW
    end
    MW --> R
    R --> E["Evaluation<br/>tilt, full, gravity-check and Euler errors ✅<br/>plots in the repo ⏳"]
    D -. "reference orientation" .-> E
    T["tests.py<br/>117 tests ✅"] -.-> core

    classDef done fill:#dff3df,stroke:#0ca30c,color:#0b0b0b
    classDef wip fill:#fdf0d5,stroke:#eda100,color:#0b0b0b
    classDef todo fill:#f0efec,stroke:#898781,color:#0b0b0b,stroke-dasharray:4 3
    class D,L,R,Q,MW,CAL,T done
    class E wip
    class FB todo
```

✅ done · 🚧 in progress · ⏳ not started

| File | Contents |
|---|---|
| `quaternion.py` | `Quaternion`: Hamilton product, scalar `*` and `/`, `+`, `−`, negation, conjugate, norm, inverse, `normalize()`, `from_axis_angle`, Euler angles (`from_euler`, `to_euler`, ZYX order), `sandwich` (`q ⊗ x ⊗ q*`, sensor → Earth) and `unsandwich` (`q* ⊗ x ⊗ q`, Earth → sensor). |
| `madgwick.py` | `Madgwick`: the filter, one sample per call to `approximate(Gyro, Accel, Mag, dt)`. |
| `calibration.py` | `fit(readings)` returns a `MagCalibration` (offset, matrix, field strength) with `apply()` and `is_disturbed()`. Ellipsoid fit by least squares, Gauss-Jordan solver and Jacobi eigen-decomposition, all by hand. |
| `load_data.py` | `load(name)` returns a `Recording` of `Sample`s (gyroscope in rad/s, accelerometer, magnetometer or `None`, cleaned reference quaternion, Euler angles) and its `dt`. `python load_data.py` prints a summary. |
| `run.py` | Runs the filter on the recordings and prints the error statistics, optionally every sample to a CSV. |
| `docs/export_viz.py` | Exports every recording to JSON for the error-timeline web page (charts, 3D playback, Euler breakdown), with `run.py`'s own functions so the numbers match. |
| `docs/viz/index.html` | The error-timeline web page. It reads its data from `docs/viz/data`. |
| `tests.py` | 117 unit tests: the quaternion algebra and Euler conversion, both error directions, the update without sensors, the calibration on synthetic distorted fields, bias compensation, and `run.py`'s Euler error. |
| `filter.py` | Empty placeholder for a common filter interface (see the roadmap). |

## Dataset

[IMU Data for AI](https://www.kaggle.com/datasets/banaankiamanesh/imu-for-ai) (Kaggle): 8 recordings of 30,000 samples, each with raw readings and a reference orientation (Euler angles and quaternion). `IMU_Data_1–5.csv` are 9-axis. `IMU_Data_1–3(No Mag).csv` are separate 6-axis recordings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/dataset_overview_dark.png">
  <img alt="Four stacked line charts over the first 2,000 samples of IMU_Data_5.csv: gyroscope angular rate up to about ±400 °/s, accelerometer readings between about −16 and 24 m/s², magnetometer readings between about −35 and 35 µT, and the reference Euler angles. The x, y and z axes are drawn in blue, orange and green." src="docs/images/dataset_overview_light.png">
</picture>

What `load_data.py` handles, found by checking the data:

- **Units:** gyroscope °/s (converted to rad/s), accelerometer m/s², magnetometer µT, Euler angles °. `Quat_0` is the scalar part `w`.
- **Sampling interval:** the files don't give it. Estimated from the gyroscope against the reference's rotation: `dt ≈ 0.00957 s` (about 104.5 Hz).
- **Reference quaternions:** normalized; the unusable ones (norm more than 0.1 away from 1, such as one near zero in `IMU_Data_5.csv`) become `None`. Compared up to sign, since `q` and `−q` are the same rotation.
- **Reference frame:** same convention as the filter (sensor → Earth), but its Earth frame is ENU (x east, y north, z up). `run.py` turns it into the filter's frame with a −90° rotation about z (`ENU_TO_FILTER`).
- **Euler columns:** `Euler_x` and `Euler_y` are minus the roll and pitch of the reference quaternion (`to_euler()`, ZYX, in its ENU frame). The median difference is 0.03°, but they aren't an exact copy: away from pitch ±90°, 4% of samples differ by more than 1° (up to 15°), and near ±90°, where roll can't be told apart from yaw, roll can differ by up to 97°. `Euler_z` (0–360°) only matches minus the yaw when the sensor is nearly level, and no standard formula reproduces it. The evaluation therefore uses the quaternion, not these columns.
- **Header:** `IMU_Data_1.csv` has a space-padded header, which is stripped.
- **Magnetometer:** mostly calibrated by the sensor already. The pooled fit finds almost no hard-iron offset; x reads about 6% weak and z about 3% strong. The field is about 32.7 µT. `IMU_Data_4.csv` has a strong disturbance, up to 446 µT.

## Results

`python run.py` with the defaults (`β = 0.04`, magnetometer calibrated, disturbed readings skipped, no bias compensation). Errors in degrees, against the sensor's own orientation:

| Recording | Tilt mean | Tilt p95 | Full mean | Full p95 | Gravity check: filter | Gravity check: reference |
|---|---:|---:|---:|---:|---:|---:|
| IMU_Data_1 | 14.21 | 34.17 | 16.73 | 35.41 | 3.84 | 2.56 |
| IMU_Data_1 (No Mag) | 5.22 | 10.67 | – | – | 4.13 | 4.38 |
| IMU_Data_2 | 27.40 | 40.99 | 39.59 | 65.71 | 5.95 | 7.80 |
| IMU_Data_2 (No Mag) | 7.72 | 17.24 | – | – | 1.18 | 1.80 |
| IMU_Data_3 | 8.48 | 24.60 | 16.40 | 47.16 | 6.13 | 6.46 |
| IMU_Data_3 (No Mag) | 4.86 | 10.67 | – | – | 0.79 | 1.28 |
| IMU_Data_4 | 8.49 | 15.59 | 11.72 | 21.14 | 5.98 | 6.84 |
| IMU_Data_5 | 6.20 | 12.69 | 9.86 | 17.56 | 12.78 | 12.47 |

- **Tilt** is the angle between the "up" of the estimate and of the reference. It ignores heading, so it works for every recording.
- **Full** is the whole rotation between the two, `2·acos(|⟨q_est, q_ref⟩|)`. Only for 9-axis recordings: without a magnetometer the heading can't be observed.
- **Gravity check:** when the sensor is nearly still (`|a|` within 0.5 m/s² of 9.81 and `|ω|` under 30 °/s), the accelerometer points straight up, so it is an independent check. Mean angle between each orientation's "up" and the accelerometer, per sample.

The same run also splits the error by axis: roll, pitch and yaw (ZYX) of the estimate minus those of the reference, wrapped to ±180°. The mean shows a steady offset on one axis, the RMS its overall size. Samples within 10° of pitch ±90° are left out, because roll and yaw can't be told apart there (2–7% of each recording).

| Recording | Roll mean | Roll RMS | Pitch mean | Pitch RMS | Yaw mean | Yaw RMS |
|---|---:|---:|---:|---:|---:|---:|
| IMU_Data_1 | 1.76 | 20.52 | −2.34 | 11.98 | −4.26 | 18.48 |
| IMU_Data_1 (No Mag) | −0.71 | 5.88 | −0.10 | 4.12 | – | – |
| IMU_Data_2 | 1.13 | 35.04 | 0.62 | 19.18 | −22.76 | 41.23 |
| IMU_Data_2 (No Mag) | −0.46 | 12.02 | −0.00 | 7.19 | – | – |
| IMU_Data_3 | 0.57 | 12.29 | −0.07 | 7.25 | −12.21 | 20.58 |
| IMU_Data_3 (No Mag) | 0.17 | 6.35 | 0.12 | 4.20 | – | – |
| IMU_Data_4 | 1.38 | 10.88 | −0.51 | 6.46 | −6.15 | 11.80 |
| IMU_Data_5 | 0.79 | 8.43 | −0.82 | 4.77 | 3.13 | 11.82 |

What the runs show:

- **The reference isn't ground truth.** On the gravity check the filter is as close to the accelerometer as the reference is, or closer, in 6 of 8 recordings. Most of the large `IMU_Data_2` error is the reference drifting, including a jump of about 45° near 255 s.
- **Roll and pitch have almost no steady offset** (means within ±2.4°): their error is noise and lag during motion, not a misalignment. Roll RMS is larger than pitch RMS everywhere because roll, measured after pitch, is magnified as pitch grows steep. **Yaw has steady offsets of up to −23°** in the 9-axis recordings: the filter and the reference disagree on where north is. The gravity check can't say which one is right, since it only sees "up".
- **`β`:** a sweep puts 0.03–0.05 rad/s closest to the reference; 0.04 is the default. `dt` is not a tuning knob: it must match the real sampling interval, and setting it 20% off multiplies the errors by 4 to 14.
- **Magnetometer calibration** helps a little. Skipping disturbed readings matters mostly for `IMU_Data_4`.
- **Gyroscope bias compensation doesn't help here.** Updated at every sample, as in the paper, it makes things much worse (mean full error 18.9° → 28.5° at `ζ = 0.003`): during fast motion the correction is often wrong, and the bias absorbs it. Updated only at rest, its estimates are sensible (0.1–0.4 °/s) and the errors barely change, slightly worse on `IMU_Data_5`. The sensor most likely removes its gyroscope offset itself, so `ζ` stays 0.

## Usage

Python 3.12 or later (for `math.sumprod`), standard library only.

```python
from madgwick import Madgwick
from load_data import load

rec = load("IMU_Data_5")
f = Madgwick(beta=0.04)
for s in rec:
    f.approximate(s.gyro, s.accel, s.mag, rec.dt)
print(f.quaternion)
```

```bash
python -m unittest tests -v               # run the tests
python load_data.py                       # summary of every recording
python run.py                             # every recording, default settings
python run.py IMU_Data_5 --beta 0.05      # chosen recordings and gain
python run.py IMU_Data_5 --csv out.csv    # also save every sample's estimate and errors
python run.py --no-mag-cal                # magnetometer readings as recorded
python run.py --zeta 0.01                 # gyroscope bias compensation, updated at rest
python run.py --zeta 0.01 --bias-anytime  # ... updated at every sample, as in the paper
python docs/make_figures.py               # regenerate the README figures (needs numpy and matplotlib)
python docs/export_viz.py                 # rebuild the web page's data in docs/viz/data (--out, --beta)
python -m http.server -d docs/viz         # then open http://localhost:8000 to see the page
```

Other `run.py` options: `--skip` (seconds left out at the start) and `--mag-tolerance` (fraction of the field strength beyond which a reading is skipped, default 0.15). `python run.py -h` lists them all. A full run of the 8 recordings takes about 13 seconds.

## Roadmap

```mermaid
flowchart LR
    P1["1 · Quaternion<br/>foundations<br/>✅"] --> P2["2 · Data<br/>loading<br/>✅"] --> P3["3 · IMU mode<br/>(6-axis)<br/>✅"] --> P4["4 · MARG mode<br/>(9-axis)<br/>✅"] --> P5["5 · Evaluation<br/>🚧"] --> P6["6 · Extensions<br/>⏳"]

    classDef done fill:#dff3df,stroke:#0ca30c,color:#0b0b0b
    classDef wip fill:#fdf0d5,stroke:#eda100,color:#0b0b0b
    classDef todo fill:#f0efec,stroke:#898781,color:#0b0b0b,stroke-dasharray:4 3
    class P1,P2,P3,P4 done
    class P5 wip
    class P6 todo
```

1. **Quaternion foundations** ✅ (`quaternion.py`): `+`, `−`, negation, `normalize()`, vector rotation (`sandwich`, `unsandwich`), Euler conversion.
2. **Data loading** ✅ (`load_data.py`).
3. **IMU mode** ✅: prediction, gradient-descent correction with the accelerometer, fusion with `β`.
4. **MARG mode** ✅: magnetometer term, magnetic distortion compensation, magnetometer calibration with disturbance skipping, gyroscope bias compensation (`ζ`, optionally at rest only).
5. **Evaluation:** ✅ tilt, full, gravity-check and per-axis Euler errors, `β` tuning. Left: plots generated in the repo.
6. **Extensions:** compare other filters (complementary, Mahony, EKF) through `filter.py`; speed things up with NumPy.

## References

- S. O. H. Madgwick, *An efficient orientation filter for inertial and inertial/magnetic sensor arrays*, technical report, University of Bristol, 2010.
- S. O. H. Madgwick, A. J. L. Harrison, R. Vaidyanathan, *Estimation of IMU and MARG orientation using a gradient descent algorithm*, IEEE ICORR, 2011.
