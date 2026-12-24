"""4D-STEM calibration on the native detector grid. No Qt or PtyRAD imports."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal.windows import tukey
from scipy.special import ndtr
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class Settings:
    kv: float = 60.0
    angle: float = 32.0
    step_nm: float = 0.03125
    window: int | None = None
    dark_radius: float | None = None
    threshold: float | None = None
    deep_steps: int = 19
    interior_steps: int = 7
    smooth: float = 1.0
    transpose: bool | str = "auto"
    branch: int | str = "auto"
    order: int = 6
    frequencies: tuple | None = None

    def validate(self):
        require(
            all(
                np.isfinite(v) and v > 0
                for v in (
                    self.kv,
                    self.angle,
                    self.step_nm,
                    self.deep_steps,
                    self.interior_steps,
                    self.smooth,
                )
            ),
            "电压、半角、步长、取样距离和质心平滑参数须为正数。",
        )
        require(
            self.transpose in (True, False, "auto") and self.branch in (0, 180, "auto"),
            "检查轴序和分支。",
        )
        require(self.order in (4, 5, 6), "最高阶数应为 4、5 或 6。")
        require(
            self.threshold is None or 0 < self.threshold < 1,
            "暗场阈值必须在 0 和 1 之间。",
        )


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def wavelength(kv):
    """Relativistic de Broglie wavelength in Å for an electron at kv kilovolts."""
    c = 299792458.0
    hc = 6.62607015e-34 * c / 1.602176634e-19 * 1e-3 * 1e10
    rest_kev = 9.1093837015e-31 * c * c / 1.602176634e-19 * 1e-3
    return float(hc / np.sqrt((2 * rest_kev + kv) * kv))


def quiet(percent, stage):
    pass


def fit_disk(I):
    """以半高连通域初始化，用展宽的圆盘强度和常数背景拟合实测边沿。"""
    yy, xx = np.indices(I.shape)
    floor = np.percentile(I, 15)
    top = np.percentile(I, 99.85)
    labels, n = ndi.label(I > floor + 0.5 * (top - floor))
    require(n > 0 and top > floor, "找不到亮场盘，检查是否输入了衍射帧。")
    mask = labels == (1 + np.argmax(np.bincount(labels.ravel())[1:]))
    y0, x0 = ndi.center_of_mass(mask)
    r0 = np.sqrt(mask.sum() / np.pi)
    require(r0 >= 3, "光阑太小或有异常亮点，请检查平均衍射图。")
    sel = np.hypot(yy - y0, xx - x0) < 1.5 * r0 + 2
    Y, X, obs = yy[sel], xx[sel], I[sel] / top

    def residual(v):
        cy, cx, r, b, h, bg = v
        return h * ndtr((r - np.hypot(Y - cy, X - cx)) / b) + bg - obs

    p0 = [y0, x0, r0, 0.45, 1.0, np.clip(floor / top, 0, 0.4)]
    fit = least_squares(
        residual,
        p0,
        bounds=(
            [y0 - r0, x0 - r0, 0.6 * r0, 0.075, 0.15, -0.10],
            [y0 + r0, x0 + r0, 1.45 * r0, max(1, r0 / 3), 2.0, 0.5],
        ),
        loss="soft_l1",
        f_scale=0.08,
    )
    require(fit.success, "圆盘拟合未收敛，请检查光阑边缘。")
    y, x, r, b, h, bg = fit.x
    require(
        min(y, x, I.shape[0] - 1 - y, I.shape[1] - 1 - x) > r, "亮场盘超出探测器边界。"
    )
    return np.array([y, x]), float(r), float(b), float(h * top), float(bg * top)


def otsu(a):
    counts, bins = np.histogram(a, bins=512)
    center = 0.5 * (bins[1:] + bins[:-1])
    w = np.cumsum(counts) / counts.sum()
    m = np.cumsum(counts * center) / counts.sum()
    score = (m[-1] * w - m) ** 2 / np.maximum(w * (1 - w), 1.0e-15)
    return float(bins[1 + np.argmax(score[:-1])])


def moments(data, center, inner, progress):
    sy, sx, hy, hx = data.shape
    # 按约 32 MiB 分块，避免把整份 4D NPY 转成双精度。
    yy, xx = np.indices(data.shape[-2:])
    y, x = yy - center[0], xx - center[1]
    kernel = np.stack([np.ones_like(y), y, x, np.hypot(y, x) > inner], -1).reshape(
        -1, 4
    )
    mom = np.empty((sy, sx, 4))
    rows = max(1, (32 << 20) // (sx * hy * hx * 8))
    neg = 0
    for j in range(0, sy, rows):
        progress(4 + int(26 * j / sy), "分块计算质心与虚拟 ADF")
        a = np.array(data[j : j + rows], dtype="f8", copy=True, order="C")
        require(np.isfinite(a).all(), f"扫描行 {j} 附近含 NaN 或无穷值。")
        neg += np.count_nonzero(a < 0)
        np.maximum(a, 0, out=a)
        mom[j : j + len(a)] = (a.reshape(-1, hy * hx) @ kernel).reshape(len(a), sx, 4)

    dose = mom[..., 0]
    valid = (dose > 0) & np.isfinite(mom).all(-1)
    require(valid.sum() > 0.5 * sy * sx, "无效帧过多，请检查数据。")
    u = mom[..., 1:] / np.where(valid, dose, np.nan)[..., None]
    com, adf = u[..., :2], u[..., 2]
    med = np.nanmedian(com, axis=(0, 1))
    d0 = np.median(dose[valid])
    dev = np.linalg.norm(com - med, axis=2)
    # 对低剂量变化较大的扫描，阈值随稳健标准差放宽。
    mad = lambda a: 1.4826 * np.median(np.abs(a - np.median(a)))
    low = d0 - max(0.02 * d0, 8 * mad(dose[valid]))
    high = max(0.2, np.nanmedian(dev) + 10 * mad(dev[valid]))
    bad = ~valid | (dose < low) | (dev > high)
    require(bad.mean() < 0.25, "异常帧较多，检查剂量、质心阈值和轴序。")
    idx = tuple(
        ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
    )
    return dose, com[idx], adf[idx], bad, neg / data.size


def minimum_curl(field, ok, smooth):
    y, x = [ndi.gaussian_filter(u, smooth) for u in np.moveaxis(field, -1, 0)]
    a, b = np.gradient(y)
    c, d = np.gradient(x)
    curl, div = (c - b)[ok], (a + d)[ok]

    def loss(deg):
        t = np.deg2rad(deg)
        return float(np.mean(np.abs(curl * np.cos(t) - div * np.sin(t))))

    angles = np.arange(-90.0, 91.0)
    curve = np.array([loss(t) for t in angles])
    t0 = angles[curve.argmin()]
    opt = minimize_scalar(loss, method="bounded", bounds=(t0 - 2, t0 + 2))
    return float((opt.x + 90) % 180 - 90), float(opt.fun), curve


def rotation(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def integrate_com(field, deg):
    sy, sx = field.shape[:2]
    # 矢量数据按行存储，右乘 R(θ) 等价于对列向量左乘 R(−θ)。
    y, x = np.moveaxis(field @ rotation(deg), -1, 0)
    fy, fx = np.meshgrid(np.fft.fftfreq(sy), np.fft.fftfreq(sx), indexing="ij")
    spectrum = (
        -1j
        * (fy * np.fft.fft2(y) + fx * np.fft.fft2(x))
        / (2 * np.pi * (fy**2 + fx**2 + 0.025**2))
    )
    return np.fft.ifft2(spectrum).real


def highpass(a):
    return ndi.gaussian_filter(a, 0.5) - ndi.gaussian_filter(a, 3.0)


def iter_selected(arr, mask, swap, window=None, block=192):
    """Extract only selected patterns, keeping C order even for HDF5 inputs."""
    coords = np.argwhere(mask)
    # Group small HDF5 reads by row to avoid two-axis fancy indexing.
    for j in range(0, len(coords), block):
        y, x = coords[j : j + block].T
        if isinstance(arr, np.ndarray):
            frames = arr[y, x]
        else:
            frames = np.concatenate(
                [arr[int(row), x[y == row], :, :] for row in np.unique(y)]
            )
        if swap:
            frames = frames.swapaxes(-1, -2)
        if window is not None:
            y0, x0, n = window
            frames = frames[:, y0 : y0 + n, x0 : x0 + n]
        yield j, (y, x), np.maximum(frames, 0).astype("f4")


def phase_basis(order_limit):
    terms = []
    for n in range(2, order_limit + 1):
        for m in range(n % 2, n + 1, 2):
            terms.append((n, m, "cos"))
            if m:
                terms.append((n, m, "sin"))
    return terms


def poly(y, x, coeff, terms):
    w = x + 1j * y
    b = x * x + y * y
    chi = np.zeros_like(b, dtype=float)
    for (n, m, kind), c in zip(terms, coeff):
        z = w**m * b ** ((n - m) // 2)
        chi += c * (z.real if kind == "cos" else z.imag)
    return chi


def remove_tilt(y, x, coeff, terms):
    Yg, Xg = np.indices((400, 400)) / 200.0 - 1
    unit = Xg**2 + Yg**2 < 1
    gy, gx = (d[unit].mean() * 200 for d in np.gradient(poly(Yg, Xg, coeff, terms)))
    return poly(y, x, coeff, terms) - gy * y - gx * x


def fit_response(
    raw,
    swap,
    crop,
    u,
    v,
    radius,
    blur,
    support,
    Q,
    step_A,
    inside,
    window,
    ref_dose,
    dose,
    q_ap,
    terms,
    R,
    order_limit,
    progress,
):
    # 只累加片内有效点，不将真空帧或旧重构传入拟合。
    k = len(Q)
    hit = (np.hypot(u, v) * radius < radius + 1.0) & support
    yy, xx = np.nonzero(hit)
    y, x = u[hit], v[hit]
    E = np.exp((-2j * np.pi * step_A) * (Q @ np.array(np.nonzero(inside))))
    wt = window[inside]
    E = (E - (E @ wt)[:, None]) * wt
    E = np.concatenate([E.real, E.imag]).astype("f4")
    Z = np.zeros((2 * k, len(y)), dtype=float)
    for j, idx, arr in iter_selected(raw, inside, swap, crop, block=512):
        progress(48 + int(14 * j / len(wt)), "提取片内衍射响应")
        D = arr[:, yy, xx]
        D *= (ref_dose / dose[idx])[:, None]
        Z += E[:, j : j + len(arr)] @ D
    Z = Z[:k] + 1j * Z[k:]
    zn = np.linalg.norm(Z, axis=1)
    require(np.all(zn > 1.0e-10), "片内复衍射信号太弱，请检查所选频率。")
    Z /= zn[:, None]

    def model(p):
        q = Q @ p[:4].reshape(2, 2).T / q_ap
        dy, dxq = q[:, 0, None], q[:, 1, None]

        def pupil(a, b):
            r2 = a * a + b * b
            # 真空图拟合的是强度盘边沿，预测复瞳面时取振幅。
            amp = np.sqrt(ndtr((1 - np.sqrt(r2)) * radius / blur))
            gamma = np.exp(-0.5 * (p[4] * (y * y + x * x - r2)) ** 2)
            return amp * gamma * np.exp(1j * poly(a, b, p[5:], terms))

        m = pupil(y, x)
        T = 1j * (m.conj() * pupil(y - dy, x - dxq) - m * pupil(y + dy, x + dxq).conj())
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1.0e-14)
        c = np.sum(T.conj() * Z, axis=1)
        return T * c[:, None], abs(c)

    pct = 62

    def residual(p):
        progress(pct, "拟合像差、部分相干性与扫描形变")
        diff = model(p)[0] - Z
        # 弱正则化限制不可辨识的畸变和高阶系数。
        return np.r_[
            diff.real.ravel(),
            diff.imag.ravel(),
            0.15 * (p[:4] - R.ravel()),
            0.005 * p[5:],
        ]

    trials = []
    for start in (0.0, -3.0, 3.0):
        p0 = np.r_[R.ravel(), 2.0, start, np.zeros(len(phase_basis(4)) - 1)]
        pct += 5
        trials.append(least_squares(residual, p0, max_nfev=36, ftol=1e-6))
    res = min(trials, key=lambda a: a.cost)
    for order in range(5, order_limit + 1):
        pct += 6
        p0 = np.pad(res.x, (0, 5 + len(phase_basis(order)) - len(res.x)))
        res = least_squares(residual, p0, max_nfev=60, ftol=1.0e-7)
    p = res.x.copy()
    p[4] = abs(p[4])
    _, corr = model(p)
    reciprocal = p[:4].reshape(2, 2)
    require(np.linalg.det(reciprocal) > 0, "拟合出现镜像，先检查探测器轴序和峰选择。")
    _, stretch, Vt = np.linalg.svd(np.linalg.inv(reciprocal).T)
    M = R @ Vt.T @ np.diag(stretch) @ Vt
    return p, M, stretch, corr, res


axes = (-2, -1)


def fft2c(a):
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(a, axes=axes), norm="ortho"), axes=axes
    )


def ifft2c(a):
    return np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(a, axes=axes), norm="ortho"), axes=axes
    )


def decompose(a, z, sigma):
    # 用带主元的 Cholesky 将 K 近似成 L Lᵀ，只按需计算列，不分配巨大的像素数平方矩阵。
    # 再对 L 作 SVD，得到 K 的正交本征模和对应的特征值。
    residual = a * a
    trace = residual.sum()
    cols = []
    for _ in range(min(256, len(a))):
        pivot = int(np.argmax(residual))
        if residual.sum() <= 1e-13 * trace or residual[pivot] <= 0:
            break
        col = a * a[pivot] * np.exp(-0.5 * (sigma * (z - z[pivot])) ** 2)
        for old in cols:
            col -= old * old[pivot]
        col /= np.sqrt(residual[pivot])
        residual = np.maximum(residual - col * col, 0)
        cols.append(col)
    require(
        cols and residual.sum() < 1e-10 * trace, "互强度近似未收敛，请核查 σ 和光阑。"
    )
    U, S, _ = np.linalg.svd(np.column_stack(cols), full_matrices=False)
    rank = np.count_nonzero(S**2 > 1e-13 * trace)
    return U[:, :rank], S[:rank], trace


def make_probe(cal, k):
    """Decompose a fitted mutual intensity, preserving the measured pupil power."""
    require(isinstance(k, (int, np.integer)) and k > 0, "模式数应为正整数。")
    a, amplitude, chi, support = (cal[t] for t in ("a", "amplitude", "chi", "support"))
    N = amplitude.shape[0]
    basis, svals, trace = (cal[t] for t in ("basis", "svals", "trace"))
    require(
        k <= len(svals),
        f"请求 {k} 模式超过当前核可分辨的数值秩 {len(svals)}，请减少模式数。",
    )
    components = basis[:, :k] * svals[:k]
    norms = np.linalg.norm(components, axis=1)
    require(norms.min() > 0, "支撑区中有行的模式振幅为零。")
    components *= (a / norms)[:, None]
    U, S, _ = np.linalg.svd(components, full_matrices=False)
    # SVD 的右侧酉变换不改变逐像素的总强度。相位因子只加一次。
    pupil = np.zeros((k, N, N), dtype=np.complex128)
    pupil[:, support] = (U * S).T * np.exp(1j * chi[support])
    probe = np.ascontiguousarray(ifft2c(pupil), dtype="complex64")
    back = fft2c(probe.astype("complex128"))
    summed = np.sum(abs(back) ** 2, axis=0)
    target = amplitude**2
    err = np.linalg.norm(summed - target) / np.linalg.norm(target)
    F = probe.reshape(k, -1).astype("complex128")
    gram = F @ F.conj().T
    powers = np.real(np.diag(gram))
    corr_mat = gram / np.sqrt(np.outer(powers, powers))
    offdiag = float(np.max(abs(corr_mat - np.eye(k))))
    require(
        np.isfinite(probe).all() and err < 1e-5 and offdiag < 1e-5,
        "模式正交性或光阑强度回代未通过。",
    )
    return dict(
        probe=probe,
        power=powers / powers.sum(),
        retained=float(np.sum(svals[:k] ** 2) / trace),
        intensity_error=float(err),
        orthogonality_error=offdiag,
    )


def calibrate(raw, cfg=Settings(), progress=quiet, preview=None):
    """Fit only from the given raw intensities, never from reconstructed objects."""
    cfg.validate()
    require(
        raw.ndim == 4 and raw.dtype.kind in "fiu", "需要四维实数数组 [Y, X, qy, qx]。"
    )
    require(
        min(raw.shape) >= 16 and raw.shape[-1] == raw.shape[-2],
        "每轴至少 16 像素，衍射帧应为正方形。",
    )
    with threadpool_limits(limits=1, user_api="blas"):
        return _fit(raw, cfg, progress, preview)


def _fit(raw, cfg, progress, preview):
    sy, sx, hy, hx = raw.shape
    step_A = 10 * cfg.step_nm
    lam_A = wavelength(cfg.kv)
    q_ap = cfg.angle * 1e-3 / lam_A
    progress(2, "识别明场盘")
    avg = np.nanmean(
        raw[:: max(1, sy // 18), :: max(1, sx // 18)], axis=(0, 1), dtype="f8"
    )
    center0, radius0, *_ = fit_disk(avg)
    inner_adf = (
        float(cfg.dark_radius) if cfg.dark_radius is not None else 1.46 * radius0
    )
    require(
        radius0 < inner_adf < min(hy, hx) * 0.68,
        "虚拟暗场半径须大于光阑半径，且覆盖探测器中可用的盘外像素。",
    )
    dose, com, adf, bad, negative = moments(raw, center0, inner_adf, progress)
    smooth = ndi.gaussian_filter(adf, 1.65)
    threshold = otsu(smooth[~bad]) if cfg.threshold is None else float(cfg.threshold)
    material = smooth > threshold
    require(material.any() and (~material).any(), "未分出两区，请调整 ADF 分区阈值。")
    d_vac, d_mat = (
        ndi.distance_transform_edt(~material),
        ndi.distance_transform_edt(material),
    )
    bg = (d_vac >= cfg.deep_steps) & ~bad
    inside = (d_mat > cfg.interior_steps) & ~ndi.binary_dilation(bad, iterations=3)
    if preview:
        preview(
            dict(
                avg=avg,
                adf=adf,
                bg=bg,
                inside=inside,
                center0=center0,
                radius0=radius0,
                inner_adf=inner_adf,
                threshold=threshold,
            )
        )
    progress(32, "最小旋度和 180° 判向")
    require(
        bg.sum() >= 16 and inside.sum() >= 128,
        "用于标定的真空或片内点不足，检查 ADF 分割与距离。",
    )
    require(
        np.median(smooth[inside]) > 1.1 * np.median(smooth[bg]),
        "两区反差太弱，不能可靠确认真空。",
    )
    valid = ~ndi.binary_dilation(bad, iterations=max(3, int(np.ceil(4 * cfg.smooth))))
    valid[[0, -1], :] = False
    valid[:, [0, -1]] = False
    require(valid.sum() >= 128, "用于旋度估计的有效位置过少。")
    trials = [minimum_curl(c, valid, cfg.smooth) for c in (com, com[..., ::-1])]
    scores = np.array([a[1] for a in trials])
    swap = bool(scores.argmin()) if cfg.transpose == "auto" else bool(cfg.transpose)
    theta0, _, _ = trials[int(swap)]
    field = com[..., ::-1] if swap else com
    first = integrate_com(field, theta0)
    ref_mask = valid & inside
    require(ref_mask.sum() >= 16, "判向区域过小，请核对片内掩膜。")
    rho = float(np.corrcoef(highpass(first)[ref_mask], highpass(adf)[ref_mask])[0, 1])
    if cfg.transpose == "auto":
        require(
            scores.min() < 0.95 * scores.max(),
            "两种轴序的旋度太接近。请在分区与拟合设置中指定探测器轴序。",
        )
    if cfg.branch == "auto":
        require(
            np.isfinite(rho) and abs(rho) >= 0.10,
            "iCOM 与 ADF 相关性弱，请用已知参考判断方向并手动选择分支。",
        )
        branch = 180 if rho < 0 else 0
    else:
        branch = int(cfg.branch)
    theta = (theta0 + branch + 180) % 360 - 180
    icom = first * (1 if branch == 0 else -1)
    R = rotation(theta)
    progress(37, "从深真空标定光阑振幅")
    ref_dose = float(dose[bg].mean())
    vac_full = np.zeros(raw.shape[-2:], dtype="f8")
    for _, idx, frames in iter_selected(raw, bg, swap):
        progress(37, "从深真空标定光阑振幅")
        vac_full += np.sum(
            frames * (ref_dose / dose[idx])[:, None, None], axis=0, dtype="f8"
        )
    vac_full /= bg.sum()
    center, radius, blur, _, _ = fit_disk(vac_full)
    ny, nx = vac_full.shape
    if cfg.window is None:
        require(ny == nx and ny % 2 == 0, "保留全帧需要正方形偶数探测器。")
        N = ny
    else:
        require(
            isinstance(cfg.window, int)
            and cfg.window % 2 == 0
            and 0 < cfg.window <= min(ny, nx),
            "探针边长需要是不超过探测器尺寸的正偶数。",
        )
        N = cfg.window
    start = np.clip(np.rint(center).astype(int) - N // 2, 0, np.array([ny, nx]) - N)
    y0, x0 = map(int, start)
    crop = (y0, x0, N)
    vac = vac_full[y0 : y0 + N, x0 : x0 + N].copy()
    cy, cx = center - start
    Y, X = np.indices((N, N))
    u, v = (Y - cy) / radius, (X - cx) / radius
    ap_radius = radius + max(1.1, 3 * blur)
    require(
        min(cy, cx, N - 1 - cy, N - 1 - cx) > ap_radius,
        "窗口覆盖不了光阑。请增大探针边长或使用全帧。",
    )
    support = (np.hypot(u, v) * radius < ap_radius) & (vac > 0)
    amplitude = np.sqrt(np.where(support, vac, 0))
    da = cfg.angle / radius
    dk = da * 1e-3 / lam_A
    dx = 1.0 / (N * dk)
    progress(44, "选择片内晶格频率")
    # 片内掩膜外权重严格为零。只从一侧半平面选峰，去掉 ±q 的重复约束。
    window = (
        np.outer(tukey(sy, 0.16), tukey(sx, 0.16))
        * inside
        * np.clip(ndi.distance_transform_edt(inside) / 3, 0, 1)
    )
    require(window.sum() > 0, "片内加窗后没有有效信号。")
    window /= window.sum()
    fy, fx = [np.fft.fftshift(np.fft.fftfreq(4 * n, step_A)) for n in (sy, sx)]
    spec = np.abs(
        np.fft.fftshift(np.fft.fft2(highpass(icom) * window, s=(len(fy), len(fx))))
    )
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    qabs = np.hypot(yy, xx)
    if cfg.frequencies is None:
        local_max = ndi.maximum_filter(spec, size=11) == spec
        picks = []
        sep = max(2.0 / (min(sy, sx) * step_A), 0.16 * q_ap)
        for low, high, npeaks in ((0.50, 0.95, 3), (0.98, 1.56, 3)):
            possible = (
                local_max
                & (qabs > low * q_ap)
                & (qabs < high * q_ap)
                & ((yy > 0) | ((yy == 0) & (xx > 0)))
            )
            cand = np.argwhere(possible)
            taken = 0
            for a, b in cand[np.argsort(spec[possible])[::-1]]:
                point = np.array([fy[a], fx[b]])
                if all(
                    min(np.linalg.norm(point - p), np.linalg.norm(point + p)) > sep
                    for p in picks
                ):
                    picks.append(point)
                    taken += 1
                if taken == npeaks:
                    break
        Q = np.array(picks)
    else:
        Q = np.asarray(cfg.frequencies, dtype=float)
    require(
        Q.ndim == 2
        and Q.shape[1] == 2
        and len(Q) >= 4
        and np.linalg.matrix_rank(Q) == 2
        and np.all(np.linalg.norm(Q, axis=1) < 2 * q_ap)
        and np.all(np.abs(Q) <= 0.5 / step_A),
        "需要至少四个有效且不共线的片内频率，请检查采样或手动输入频率。",
    )
    terms = phase_basis(cfg.order)
    p, M, stretch, corr, fit = fit_response(
        raw,
        swap,
        crop,
        u,
        v,
        radius,
        blur,
        support,
        Q,
        step_A,
        inside,
        window,
        ref_dose,
        dose,
        q_ap,
        terms,
        R,
        cfg.order,
        progress,
    )
    sigma = float(p[4])
    chi = remove_tilt(u, v, p[5:], terms)
    require(
        fit.success
        and np.isfinite(p).all()
        and min(stretch) > 0.65
        and max(stretch) < 1.55,
        "拟合未收敛或形变过大。请复核输入、频率和轴序，或降低最高阶数。",
    )
    require(
        corr.min() > 0.25 and np.median(corr) > 0.55,
        "相关性不足，检查片内频率或简化相位模型。",
    )
    progress(92, "分解互强度矩阵")
    a = amplitude[support]
    z = (u * u + v * v)[support]
    basis, svals, trace = decompose(a, z, sigma)
    progress(97, "计算全场扫描坐标")
    scan = np.indices((sy, sx)).reshape(2, -1).T
    require(
        np.isfinite(dose).all() and (dose > 0).all(),
        "全场存在零剂量或无效帧，请先检查原始数据。",
    )
    relative = (scan - (np.array([sy, sx]) - 1) / 2) @ M.T * step_A / dx
    extent = np.ceil(1.2 * (np.ptp(relative, axis=0) + N)).astype(int)
    origin = extent // 2 - 0.5 * (relative.max(0) + relative.min(0))
    positions = relative + origin
    require(
        np.all(positions.min(0) > N // 2)
        and np.all(positions.max(0) + N // 2 < extent),
        "扫描位置超出了物体画布。",
    )
    return dict(
        cfg=cfg,
        shape=tuple(raw.shape),
        avg=avg,
        adf=adf,
        bg=bg,
        inside=inside,
        material=material,
        bad=bad,
        com=com,
        dose=dose,
        negative=negative,
        threshold=threshold,
        inner_adf=inner_adf,
        theta=theta,
        branch=branch,
        rho=rho,
        swap=swap,
        scores=scores,
        curves=np.array([t[2] for t in trials]),
        icom=icom,
        center=center,
        radius=radius,
        blur=blur,
        lam_A=lam_A,
        step_A=step_A,
        da=da,
        dx=dx,
        crop=crop,
        vac=vac,
        amplitude=amplitude,
        support=support,
        chi=chi,
        Q=Q,
        spectrum=spec.astype("f4"),
        terms=terms,
        p=p,
        M=M,
        corr=corr,
        sigma=sigma,
        basis=basis,
        svals=svals,
        trace=trace,
        a=a,
        origin=origin,
        scan=scan,
        positions=positions,
        extent=extent,
    )
