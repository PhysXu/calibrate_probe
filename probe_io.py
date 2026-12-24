"""Local, read-only acquisition inputs and atomic, verified PtyRAD exports."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import yaml

from probe_core import fft2c, require

H5_TYPES = {".h5", ".hdf5"}


def datasets(path):
    found = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim == 4 and obj.dtype.kind in "fiu":
            found.append((name, tuple(obj.shape)))

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    require(found, "未找到四维实数数据集。请选择衍射数据，二维 HAADF 图不能标定探针。")
    return found


@dataclass(frozen=True)
class Source:
    path: Path | None = None
    key: str | None = None
    grid: tuple[int, int] | None = None

    def stamp(self):
        if self.path is None:
            return None
        s = self.path.stat()
        return s.st_size, s.st_mtime_ns

    @contextmanager
    def open(self):
        if self.path is None:
            from probe_demo import example

            yield example()
        elif self.path.suffix.lower() == ".npy":
            a = np.load(self.path, mmap_mode="r", allow_pickle=False)
            if a.ndim == 3:
                require(
                    self.grid is not None
                    and len(self.grid) == 2
                    and min(self.grid) > 0
                    and np.prod(self.grid) == len(a),
                    "请提供与帧数一致的 Y、X 扫描尺寸。",
                )
                a = a.reshape(*self.grid, *a.shape[-2:])
            yield a
        else:
            require(
                self.key and self.path.suffix.lower() in H5_TYPES,
                "请选择 NPY 或 HDF5 四维数据。",
            )
            with h5py.File(self.path, "r") as f:
                yield f[self.key]


def window_bounds(cal):
    y, x, n = cal["crop"]
    return [y, y + n, x, x + n]


def init_patch(source, cal, k, folder):
    """A merge snippet for init_params, with the exact detector transform."""
    raw = source.path or (folder / "example.npy")
    seed = str(folder / f"probe_{k}m.h5")
    cfg = cal["cfg"]
    sy, sx, h, w = cal["shape"]
    y, y1, x, x1 = window_bounds(cal)
    params = dict(
        probe_illum_type="electron",
        probe_kv=cfg.kv,
        probe_conv_angle=cfg.angle,
        probe_aberrations={},
        probe_pmode_max=k,
        probe_pmode_init_pows=[0.02],
        probe_source="py4DSTEM",
        probe_params=seed,
        probe_permute=None,
        probe_z_shift=None,
        probe_normalization=dict(mode="mean_total_ints"),
        pos_source="py4DSTEM",
        pos_params=seed,
        pos_N_scan_slow=sy,
        pos_N_scan_fast=sx,
        pos_N_scans=sy * sx,
        pos_scan_step_size=float(cal["step_A"]),
        pos_scan_flipT=None,
        pos_scan_rand_std=None,
        pos_scan_affine=None,
        obj_source="py4DSTEM",
        obj_params=seed,
        obj_omode_max=1,
        obj_Nlayer=1,
        meas_source="file",
        meas_params=dict(path=str(raw), key=source.key),
        meas_Npix=h,
        meas_permute=None,
        meas_reshape=[-1, h, w],
        meas_flipT=[0, 0, 1] if cal["swap"] else None,
        meas_crop=None
        if (y, y1, x, x1) == (0, h, 0, w)
        else [None, None, [y, y1], [x, x1]],
        meas_calibration=dict(mode="da", value=float(cal["da"])),
        meas_normalization=dict(mode="max_at_one"),
        meas_pad={"mode": None},
        meas_resample={"mode": None},
        simu_Npix=None,
    )
    return "# 仅替换或合并 init_params 中的对应项，保留其他设置。\n" + yaml.safe_dump(
        {"init_params": params}, allow_unicode=True, sort_keys=False
    )


def verify(path, cal, mode):
    with h5py.File(path, "r") as f:
        p = f["probe"][:]
        require(p.dtype == np.complex64 and np.isfinite(p).all(), "复数探针无效。")
        np.testing.assert_array_equal(p, mode["probe"])
        np.testing.assert_array_equal(f["positions_px"][:], cal["positions"])
        np.testing.assert_array_equal(f["scan_yx"][:], cal["scan"])
        np.testing.assert_array_equal(f["affine_yx"][:], cal["M"])
        obj = f["object"]
        require(
            obj.shape == tuple(cal["extent"])
            and obj.fillvalue == 1
            and obj[0, 0] == 1
            and obj[-1, -1] == 1,
            "初始物体画布错误。",
        )
        power = (abs(p.astype("complex128")) ** 2).sum(axis=(-2, -1))
        np.testing.assert_allclose(
            f["mode_fraction"][:], power / power.sum(), rtol=1.0e-6
        )
        back = (abs(fft2c(p.astype("complex128"))) ** 2).sum(axis=0)
        target = cal["amplitude"] ** 2
        require(
            np.linalg.norm(back - target) < 1e-5 * np.linalg.norm(target),
            "回读光阑总强度不一致。",
        )


def export(folder, source, stamp, cal, mode, demo=None):
    """No overwrites. A failed export leaves no partial output folder."""
    require(source.stamp() == stamp, "数据文件已更改，请重新标定。")
    root = Path(folder).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    k = len(mode["probe"])
    stamp_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    final = root / ("calibration_" + stamp_name)
    tmp = Path(tempfile.mkdtemp(dir=root, prefix=".probe-"))
    try:
        raw = source.path
        if raw is None:
            require(demo is not None, "缺少示例数组。")
            np.save(tmp / "example.npy", demo, allow_pickle=False)
            raw = final / "example.npy"
        seed = tmp / f"probe_{k}m.h5"
        cfg = cal["cfg"]
        with h5py.File(seed, "x") as h:
            h["probe"] = mode["probe"]
            h["mode_fraction"] = mode["power"]
            h["affine_yx"] = cal["M"]
            h["scan_yx"] = cal["scan"].astype("i4")
            h["positions_px"] = cal["positions"]
            h.create_dataset(
                "object",
                shape=tuple(cal["extent"]),
                dtype="complex64",
                fillvalue=np.complex64(1),
            )
            h.attrs.update(
                raw_path=str(raw),
                dataset_key=source.key or "",
                angle_deg=cal["theta"],
                transposed=cal["swap"],
                pixel_A=cal["dx"],
                da_mrad=cal["da"],
                step_A=cal["step_A"],
                voltage_kV=cfg.kv,
                semiangle_mrad=cfg.angle,
                window_yx=window_bounds(cal),
                origin_yx=cal["origin"],
                scan_shape_yx=cal["shape"][:2],
                sigma=cal["sigma"],
            )
            if raw.suffix.lower() == ".npy":
                h.attrs["raw_npy"] = str(raw)
        verify(seed, cal, mode)
        data = {
            name: cal[name]
            for name in (
                "p",
                "chi",
                "sigma",
                "Q",
                "corr",
                "M",
                "origin",
                "step_A",
                "theta",
                "swap",
                "support",
                "amplitude",
                "radius",
                "com",
                "icom",
                "dose",
                "adf",
                "bad",
                "material",
                "inside",
            )
        }
        np.savez_compressed(
            tmp / "calibration.npz",
            **data,
            deep_vacuum=cal["bg"],
            keep=np.ones_like(cal["bg"]),
            center_yx=cal["center"] - cal["crop"][:2],
            da_mrad=cal["da"],
            dx_A=cal["dx"],
            vacuum=cal["vac"],
            curl_angles_deg=np.arange(-90.0, 91.0),
            curl_curves=cal["curves"],
            kernel_powers=cal["svals"] ** 2 / cal["trace"],
        )
        with (tmp / "aberrations.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "radial_order",
                    "angular_order",
                    "angular_component",
                    "coefficient_rad",
                ]
            )
            writer.writerows([*term, c] for term, c in zip(cal["terms"], cal["p"][5:]))
        report = dict(
            input=str(raw),
            raw_shape=cal["shape"],
            dataset=source.key,
            settings=asdict(cfg),
            detector_transposed=cal["swap"],
            window_yx=window_bounds(cal),
            disk_center_yx=cal["center"].tolist(),
            disk_radius_px=cal["radius"],
            da_mrad=cal["da"],
            dx_A=cal["dx"],
            relative_angle_deg=cal["theta"],
            branch_deg=cal["branch"],
            base_icom_adf_corr=cal["rho"] if np.isfinite(cal["rho"]) else None,
            min_curl_original=float(cal["scores"][0]),
            min_curl_transposed=float(cal["scores"][1]),
            adf_inner_radius_px=cal["inner_adf"],
            sigma=cal["sigma"],
            affine_yx=cal["M"].tolist(),
            correlation=cal["corr"].tolist(),
            selected=len(cal["scan"]),
            deep_count=int(cal["bg"].sum()),
            interior_count=int(cal["inside"].sum()),
            flagged_frames=int(cal["bad"].sum()),
            threshold=cal["threshold"],
            clipped_fraction=cal["negative"],
            mode_count=k,
            power=mode["power"].tolist(),
            retained=mode["retained"],
            intensity_error=mode["intensity_error"],
            orthogonality_error=mode["orthogonality_error"],
        )
        (tmp / "checks.json").write_text(
            json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (tmp / "init_params.yaml").write_text(
            init_patch(source, cal, k, final), encoding="utf-8"
        )
        require(not final.exists(), "输出路径冲突，请重试。")
        tmp.rename(final)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return final
