"""Integration and numerical invariants. No external files required."""

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import yaml
from PyQt5 import QtWidgets as W

from calibrate_probe import Window
from probe_core import Settings, calibrate, fft2c, make_probe, wavelength
from probe_demo import example
from probe_io import Source, datasets, export


class CalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = example()
        cls.cal = calibrate(cls.raw)

    def test_geometry(self):
        c = self.cal
        self.assertAlmostEqual(wavelength(60), 0.048660606, places=7)
        self.assertLess(abs(c["theta"] - 18), 0.5)
        self.assertFalse(c["swap"])
        self.assertAlmostEqual(c["radius"], 8.2, places=2)
        self.assertTrue((c["bg"] & c["inside"]).sum() == 0)
        self.assertEqual(c["crop"], (0, 0, 48))
        self.assertGreater(np.min(c["corr"]), 0.95)
        np.testing.assert_array_equal(c["scan"], np.indices((96, 96)).reshape(2, -1).T)
        self.assertEqual(c["positions"].shape, (9216, 2))
        np.testing.assert_allclose(
            c["positions"][1] - c["positions"][0], c["M"][:, 1] * 0.3125 / c["dx"]
        )

    def test_opposite_detector_direction(self):
        flipped = calibrate(self.raw[:, :, ::-1, ::-1])
        self.assertEqual(flipped["branch"], 180)
        self.assertLess(flipped["rho"], -0.9)
        self.assertAlmostEqual(flipped["theta"], self.cal["theta"] - 180, places=3)

    def test_modes(self):
        c = self.cal
        for k in [1, 3, 6]:
            mode = make_probe(c, k)
            self.assertEqual(mode["probe"].dtype, np.complex64)
            self.assertEqual(mode["probe"].shape, (k, 48, 48))
            self.assertLess(mode["orthogonality_error"], 1e-5)
            self.assertTrue(np.all(np.diff(mode["power"]) <= 0))
            np.testing.assert_allclose(mode["power"].sum(), 1)
            p = fft2c(mode["probe"].astype("complex128"))
            np.testing.assert_allclose(
                (abs(p) ** 2).sum(axis=0), c["amplitude"] ** 2, atol=2.0e-6
            )
        with self.assertRaises(ValueError):
            make_probe(c, 64)

    def test_h5_swapped_crop(self):
        with TemporaryDirectory() as directory:
            p = Path(directory) / "scan.h5"
            with h5py.File(p, "w") as f:
                f["measurement/data"] = self.raw.swapaxes(-1, -2)
            s = Source(p, datasets(p)[0][0])
            with s.open() as raw:
                c = calibrate(raw, Settings(window=32))
            self.assertTrue(c["swap"])
            self.assertEqual(c["crop"], (8, 8, 32))
            self.assertAlmostEqual(c["dx"] * 32, self.cal["dx"] * 48, places=5)
            target = export(directory, s, s.stamp(), c, make_probe(c, 3))
            config = yaml.safe_load((target / "init_params.yaml").read_text())[
                "init_params"
            ]
            self.assertEqual(config["meas_crop"], [None, None, [8, 40], [8, 40]])
            self.assertEqual(config["meas_flipT"], [0, 0, 1])
            self.assertEqual(config["meas_params"]["key"], "measurement/data")
            self.assertEqual(config["meas_Npix"], 48)
            report = json.loads((target / "checks.json").read_text(encoding="utf-8"))
            self.assertLess(report["min_curl_transposed"], report["min_curl_original"])
            self.assertEqual(report["branch_deg"], 0)
            with h5py.File(config["probe_params"]) as f:
                self.assertEqual(f["probe"].shape, (3, 32, 32))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            calibrate(self.raw[0, 0])
        with self.assertRaises(ValueError):
            calibrate(self.raw, Settings(kv=0))
        with self.assertRaises(ValueError):
            calibrate(np.ones((32, 32, 32, 32)))
        with self.assertRaises(ValueError):
            calibrate(self.raw, Settings(window=9))
        with self.assertRaises(ValueError):
            calibrate(self.raw, Settings(threshold=0.99))

    def test_gui(self):
        app = W.QApplication.instance() or W.QApplication([])
        w = Window()
        w.show()

        def wait():
            limit = time.monotonic() + 120
            while w.task is not None:
                app.processEvents()
                time.sleep(0.01)
                self.assertLess(time.monotonic(), limit)
            app.processEvents()

        with TemporaryDirectory() as folder:
            p = Path(folder) / "test.npy"
            np.save(p, self.raw)
            stamp = p.stat().st_mtime_ns
            w.load(p)
            w.start()
            w.stop()
            wait()
            self.assertIsNone(w.mode)
            w.start()
            wait()
            self.assertIsNotNone(w.mode, w.status.text())
            w.k.setValue(6)
            self.assertEqual(w.select.count(), 6)
            w.select.setCurrentIndex(5)
            w.k.setValue(3)
            w.save_to(folder)
            wait()
            self.assertIsNotNone(w.folder, w.status.text())
            w.copy_yaml()
            config = yaml.safe_load(app.clipboard().text())["init_params"]
            seed = w.folder / "probe_3m.h5"
            for key in ["probe", "pos", "obj"]:
                self.assertEqual(config[key + "_source"], "py4DSTEM")
                self.assertEqual(config[key + "_params"], str(seed.resolve()))
            with h5py.File(seed) as h:
                np.testing.assert_array_equal(
                    h["positions_px"][:], self.cal["positions"]
                )
                self.assertTrue((h["object"][:] == 1).all())
            self.assertEqual(p.stat().st_mtime_ns, stamp)
            self.assertEqual(config["meas_params"]["path"], str(p.resolve()))
            w.angle.setValue(30)
            self.assertFalse(w.save_button.isEnabled())
            self.assertFalse(w.copy_button.isEnabled())
        w.close()


if __name__ == "__main__":
    unittest.main()
