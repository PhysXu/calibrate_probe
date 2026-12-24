# Calibrate Probe

[简体中文](README.md) · **English** · [Download source ZIP](https://github.com/PhysXu/calibrate_probe/archive/refs/heads/main.zip)

**Calibrate an electron probe from 4D-STEM diffraction patterns and export starting parameters for PtyRAD.** Drop an NPY or HDF5 file into the desktop app, check the vacuum and specimen masks, and fit the scan geometry, aperture, aberrations and partial coherence. One HDF5 file contains the complex probe modes, every scan center and a unit-transmission object.

The app processes data locally and has a Chinese interface. This guide pairs English instructions with the labels on screen. The method works best with thin specimens, a clear vacuum region and a crystalline interior. You can try the entire workflow using the built-in example.

![Overview of the synthetic edge showing the virtual ADF masks, vacuum pattern and three probe modes](docs/overview.png)

| [Aperture and aberrations](docs/optics.png) | [All modes](docs/modes.png) | [Parameters and export](docs/report.png) |
| --- | --- | --- |
| [![iCOM, pupil amplitude and phase, and interior spectrum](docs/optics.png)](docs/optics.png) | [![Probe intensity and phase](docs/modes.png)](docs/modes.png) | [![Curl, affine matrix and fit diagnostics](docs/report.png)](docs/report.png) |

The algorithms come from the `calibrate_probe.ipynb` notebook. The desktop workflow takes inspiration from [iCOM Crop](https://github.com/PhysXu/iCOM_crop). All screenshots use synthetic data. The app runs independently of Jupyter, PyTorch, PtyRAD and py4DSTEM.

## Install and run

Use Python 3.10 or newer. We recommend Python 3.12. Unpack the source ZIP and open a terminal in the directory containing `requirements.txt`.

**macOS and Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python calibrate_probe.py
```

On macOS, double-click `启动 Calibrate Probe.command` after installation. The launcher checks the local virtual environment, the active Conda environment, HyperSpy Bundle in your home directory and Python on your system path. If the executable bit was lost during extraction, run `bash "启动 Calibrate Probe.command"`.

**Windows**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe calibrate_probe.py
```

You can then use `start.bat`. With the dependencies installed in your active environment, you can also pass a file directly with `python calibrate_probe.py "path/to/data.npy"`.

## First calibration

1. **Try the example (合成示例).** With no file argument the app simulates a lattice edge with a known rotation of +18°. Expect approximately +17.96° and an aperture radius of 8.20 pixels. The simulation averages intensities over defocus using shifted pupils in the weak-phase approximation. The same fitting procedure runs on measured data. Clicking the example button resets the settings.
2. **Open your data (打开数据).** Drag in an NPY, H5 or HDF5 file. The expected order is `[Y, X, qy, qx]`, with a real-valued array, equal scan steps in both directions and square diffraction frames. For flattened NPY files with shape `[frames, qy, qx]`, supply the slow-axis scan count Y. Pick the correct dataset if an HDF5 file contains several 4D arrays. A 2D HAADF image alone cannot supply the diffraction patterns. The app opens NPY inputs as read-only memory maps and computes moments in blocks.
3. **Check the microscope settings.** Values carry over when switching files. Enter accelerating voltage (加速电压, kV), convergence semi-angle (会聚半角, mrad) and scan step (扫描步长, nm). The defaults of 60, 32 and 0.03125 belong to the example. Set probe width (探针边长) to 0 for the full detector, or enter a positive even width for an aperture-centered crop. The export retains all scan points.
4. **Start calibration (开始标定).** Check that teal regions contain only deep vacuum and orange regions lie inside the specimen. Open 分区与拟合设置 to adjust the virtual ADF inner radius, threshold, distances from the edge, center-of-mass smoothing, detector axis order, 180° branch, polynomial order or spatial frequencies. Run 重新标定 after changing these settings. Scroll to zoom, drag to pan and double-click to reset.
5. **Inspect the fit.** In 光阑与像差, check that the cyan circles mark distinct lattice peaks. In 全部模式, use 选择模式 to inspect intensity and phase. Each mode uses independent square-root intensity scaling. Phase is hidden below 0.1% of that mode’s peak intensity. Change 模式数 from 3 to 6 to reuse the fit without reading the 4D data again. A warning appears if the requested count exceeds the numerical rank.
6. **Export (导出探针).** Select a parent folder. The app writes and verifies the results in a temporary directory, then moves them into a new timestamped folder. Use 复制 init_params to copy the settings or 打开导出目录 to open the folder. The app leaves the raw files and existing YAML untouched. Reconstruction runs separately in PtyRAD.

## Use the result in PtyRAD

Merge the matching fields from the generated `init_params.yaml` into the existing `init_params` block of a **complete** PtyRAD configuration. Keep the other sections, including the optimizer, loss and reconstruction settings. This three-mode excerpt shows the shared path. Use the generated snippet for the actual file paths, sampling, dimensions and detector transforms.

```yaml
init_params:
    probe_source: py4DSTEM
    probe_params: '/path/to/probe_3m.h5'
    probe_pmode_max: 3
    pos_source: py4DSTEM
    pos_params: '/path/to/probe_3m.h5'
    obj_source: py4DSTEM
    obj_params: '/path/to/probe_3m.h5'
    probe_aberrations: {}
    probe_z_shift: null
    pos_scan_affine: null
    pos_scan_rand_std: null
```

The export targets the `py4DSTEM` reader in PtyRAD 1.0.0. Set `recon_params.INDICES_MODE.mode` to `full` to use every position. Point all three paths to **the same HDF5 file** and update them if you move it. The positions already include rotation and affine calibration. The probes already include aberrations. Your solver settings determine which parameters can change during reconstruction.

The mode powers are encoded in the complex probes. PtyRAD uses `probe_pmode_init_pows: [0.02]` for padding when the file contains too few modes. To use six fitted modes, select 6 in the app, export again and update all three paths and the mode count.

| File | Contents |
| --- | --- |
| `probe_3m.h5` or similar | `probe` as complex64 with shape (modes, y, x), `positions_px` as (scan points, 2) in (y, x) order, a 2D unit-transmission `object`, `mode_fraction`, `affine_yx` and `scan_yx` |
| `calibration.npz` | Masks, centroids, iCOM, curl curves, pupil, phase, selected frequencies, fitted parameters and geometry |
| `aberrations.csv` | Radial and angular orders, sine or cosine component, and coefficient in radians |
| `checks.json` | Input settings, crop, minimum curl for each axis order, branch choice, fit correlations, mode powers, orthogonality and pupil intensity errors |
| `init_params.yaml` | Settings for the current calibration, including a reference to the original measurements |
| `example.npy` | Synthetic input included only when exporting the built-in example |

Check exported metadata for local paths before sharing. Frames correspond to scan coordinates in C order, with x changing fastest. For a detector transpose or crop, the generated configuration keeps the raw `meas_Npix` and applies `meas_reshape`, `meas_flipT` and `meas_crop` in that order. Calibration uses per-frame dose correction to estimate the aperture and fit the response. The reconstruction settings use global normalization on the original measurements.

## Method and limitations

- A bright-field disk fit sets the initial aperture. Virtual ADF segmentation and distance transforms identify deep vacuum and the specimen interior. The fit excludes outliers in dose or centroid while the export preserves scan order. Check the input if frames have zero dose or non-finite values.
- The rotation estimate minimizes mean absolute curl of the smoothed centroid field and compares the original and transposed detector axes. The matrix maps (y, x) scan column vectors to the selected diffraction axes. The sign of the correlation between high-pass integrated center of mass (iCOM) and virtual ADF selects the 180° branch. This assumes positive contrast correlation in a thin specimen. Multiple scattering, contrast reversal and mirroring can make the automatic choice unreliable.
- The square root of the mean deep-vacuum intensity gives the pupil amplitude. The fit preserves the fractional disk center. Dividing the semi-angle by the disk radius gives the angular sampling. The relativistic electron wavelength sets the real-space scale. A vacuum intensity pattern alone cannot identify aberrations.
- Selected interior frequencies constrain a joint weak-phase fit to scan deformation, pupil phase and partial coherence from defocus spread. If the default frequency bands miss the lattice peaks, enter at least four non-collinear (qy, qx) pairs in Å⁻¹. The phase coefficients are in radians on a normalized pupil. They cannot be entered directly as microscope C10, C12 or Cs values. Higher-order solutions can be non-unique.
- For normalized squared radius z, the mutual intensity kernel is `a_i a_j exp(-σ²(z_i-z_j)²/2)` with dimensionless σ. The app retains the leading k modes, restores the measured total intensity per pupil pixel, orthogonalizes the modes, applies the aberration phase and performs a centered inverse FFT. Small numerical errors confirm consistency but do not establish a unique physical solution.
- If the masks are too small or the direction is ambiguous, verify the input units and segmentation. Use independent evidence to choose a manual branch. Inspect weak correlations before relying on a fitted mode.

## Tests and development

```sh
python -B -m unittest discover -s tests -v
python calibrate_probe.py --self-test
```

Tests cover rotation and its opposite branch, mode powers, pupil intensity, transposition, cropping, invalid input, cancellation, mode changes and verified export. The self-test runs the GUI offscreen with synthetic data in a temporary folder. Linux desktops may need additional Qt system libraries.

- `calibrate_probe.py` and `probe_view.py` implement the interface and background jobs.
- `probe_core.py` provides `Settings`, `calibrate` and `make_probe`.
- `probe_io.py` handles input, export and read-back checks.
- `probe_demo.py` generates the reproducible example.

### Build a macOS app

Use a clean virtual environment with the dependencies above. The script builds an icon, verifies the local signature and runs the packaged self-test. Choose a fresh output directory if `dist` already contains a build.

```sh
.venv/bin/python -m pip install 'pyinstaller>=6.11,<7'
.venv/bin/python build_macos.py dist
```

Open `dist/Calibrate Probe.app` in Finder. The bundle targets the build machine’s architecture. It uses an ad hoc signature and has no Apple Developer ID signature or notarization.
