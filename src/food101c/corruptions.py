"""
In-house re-implementation of the 15 ImageNet-C test corruptions and the 4
ImageNet-C validation corruptions (Hendrycks and Dietterich, ICLR 2019), written
from scratch in PyTorch and NumPy. No imagecorruptions, Wand, OpenCV, scipy or
scikit-image code is used.

Inputs are float tensors in [0, 1] of shape [B, 3, H, W] (H = W = 224, the
ImageNet-C resolution). Every random draw comes from a per-image generator
seeded by image_seed(base_seed, corruption, severity, image_index), so a given
(image, corruption, severity) is always corrupted identically regardless of
batch composition or stream order.

Severity parameters follow the public ImageNet-C 224 px parameter tables.
Known deviations from the reference implementation (documented, not hidden):
  * frost: the reference blends six photographs of frost; we blend crops of six
    procedurally generated frost textures (fractal haze plus branched ice
    dendrites), with the same blend weights.
  * glass_blur: the reference performs sequential in-place pixel swaps in a
    Python loop; we use a parallel local random displacement (each pixel copies
    a neighbour at offset in [-d, d)), between the same two Gaussian blurs.
  * motion_blur / snow: the reference calls ImageMagick motion blur; we build the
    same one-sided Gaussian-weighted line kernel (2r+1 taps) with edge clamping.
  * jpeg_compression: the reference calls libjpeg through PIL; we simulate
    baseline JPEG (JFIF YCbCr, 4:2:0 subsampling, 8x8 DCT, IJG tables scaled by
    quality) without entropy coding, which is lossless and so irrelevant.
  * the reference re-saves every corrupted image as JPEG quality 85; we only
    quantize to 8 bits.
  * spatter (validation only): simplified water / mud blobs.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

TEST_CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
VAL_CORRUPTIONS = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]
# Extra training-only shift families (never used at test time), in the spirit of
# the ImageNet-C-bar families of Mintun, Kirillov and Xie (NeurIPS 2021): chosen to
# be perceptually unlike the 15 test corruptions. The parameter tables are our own
# and are not claimed to reproduce ImageNet-C-bar.
EXTRA_TRAIN_SHIFTS = ["plasma_noise", "checkerboard_cutout", "single_freq_grating", "concentric_sine",
                      "sparkles", "inverse_sparkles", "brownish_noise", "posterize"]
TRAIN_SHIFTS = VAL_CORRUPTIONS + EXTRA_TRAIN_SHIFTS
ALL_CORRUPTIONS = TEST_CORRUPTIONS + VAL_CORRUPTIONS + EXTRA_TRAIN_SHIFTS
_CID = {n: i for i, n in enumerate(ALL_CORRUPTIONS)}


def image_seed(base_seed, corruption, severity, index):
    """Deterministic 63-bit seed per (base seed, corruption, severity, image)."""
    h = (int(base_seed) * 0x9E3779B97F4A7C15 + _CID[corruption] * 0xBF58476D1CE4E5B9
         + int(severity) * 0x94D049BB133111EB + int(index) * 0x2545F4914F6CDD1D)
    h &= (1 << 64) - 1
    h ^= h >> 31
    return h & ((1 << 63) - 1)


def _gen(seed, device):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


# ----------------------------------------------------------------------------
# filtering helpers (all exact, boundary modes stated)
# ----------------------------------------------------------------------------

def _reflect_index(i, n):
    """scipy 'reflect' (half-sample symmetric) index mapping for integer i."""
    m = np.mod(i, 2 * n)
    return np.where(m >= n, 2 * n - 1 - m, m)


_GMAT_CACHE = {}


def gaussian_matrix(n, sigma, truncate=4.0, device="cpu"):
    """n x n matrix G such that G @ v is a 1-D Gaussian filter with reflect boundary."""
    key = (n, float(sigma), float(truncate), str(device))
    if key in _GMAT_CACHE:
        return _GMAT_CACHE[key]
    r = int(truncate * sigma + 0.5)
    offs = np.arange(-r, r + 1)
    w = np.exp(-0.5 * (offs / sigma) ** 2)
    w /= w.sum()
    G = np.zeros((n, n), dtype=np.float64)
    rows = np.arange(n)
    for o, wi in zip(offs, w):
        np.add.at(G, (rows, _reflect_index(rows + o, n)), wi)
    Gt = torch.tensor(G, dtype=torch.float32, device=device)
    _GMAT_CACHE[key] = Gt
    return Gt


def gaussian_blur2d(x, sigma, truncate=4.0):
    """Separable Gaussian blur of [..., H, W] with reflect boundary."""
    H, W = x.shape[-2:]
    Gh = gaussian_matrix(H, sigma, truncate, x.device)
    Gw = gaussian_matrix(W, sigma, truncate, x.device)
    return Gh @ x @ Gw.T


def clipped_zoom(x, zoom):
    """Center crop of size ceil(H/zoom), bilinear upscale by zoom, trim to H. x: [B,C,H,W]."""
    H = x.shape[-1]
    ch = int(math.ceil(H / zoom))
    top = (H - ch) // 2
    crop = x[..., top:top + ch, top:top + ch]
    out_size = int(round(ch * zoom))
    z = F.interpolate(crop, size=(out_size, out_size), mode="bilinear", align_corners=False)
    trim = (out_size - H) // 2
    return z[..., trim:trim + H, trim:trim + H]


def motion_kernel_shifts(radius, sigma, angle_deg):
    """One-sided Gaussian line kernel (ImageMagick MotionBlurImage form): 2r+1 taps."""
    width = 2 * int(math.ceil(radius)) + 1
    i = np.arange(width)
    w = np.exp(-(i.astype(np.float64) ** 2) / (2.0 * sigma * sigma))
    w /= w.sum()
    th = math.radians(angle_deg)
    dx = np.rint(i * math.cos(th)).astype(int)
    dy = np.rint(i * math.sin(th)).astype(int)
    return w, dx, dy


def motion_blur_img(x, radius, sigma, angle_deg):
    """x: [C,H,W]; edge-clamped one-sided motion blur."""
    w, dx, dy = motion_kernel_shifts(radius, sigma, angle_deg)
    p = int(max(np.abs(dx).max(), np.abs(dy).max()))
    H, W = x.shape[-2:]
    xp = F.pad(x[None], (p, p, p, p), mode="replicate")[0]
    out = torch.zeros_like(x)
    for wi, ox, oy in zip(w, dx, dy):
        out += float(wi) * xp[:, p + oy:p + oy + H, p + ox:p + ox + W]
    return out


# ----------------------------------------------------------------------------
# colour helpers
# ----------------------------------------------------------------------------

def _rgb_to_gray(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def _brightness_hsv(x, c):
    """HSV value shift with hue and saturation held fixed (exact in RGB form)."""
    V = x.amax(dim=1, keepdim=True)
    Vn = (V + c).clamp(0, 1)
    ratio = torch.where(V > 0, Vn / V.clamp_min(1e-12), torch.zeros_like(V))
    out = x * ratio
    return torch.where(V > 0, out, Vn.expand_as(x))


def _saturate_hsv(x, c0, c1):
    V = x.amax(dim=1, keepdim=True)
    mn = x.amin(dim=1, keepdim=True)
    S = torch.where(V > 0, (V - mn) / V.clamp_min(1e-12), torch.zeros_like(V))
    Sn = (S * c0 + c1).clamp(0, 1)
    rng = (V - mn)
    k = torch.where(rng > 1e-12, (V - x) / rng.clamp_min(1e-12), torch.zeros_like(x))
    return V - Sn * V * k


# ----------------------------------------------------------------------------
# JPEG simulation
# ----------------------------------------------------------------------------

_LUMA_Q = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64).reshape(8, 8)
_CHROMA_Q = np.array([
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99], dtype=np.float64).reshape(8, 8)


def _q_table(base, quality):
    scale = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality
    return np.clip(np.floor((base * scale + 50.0) / 100.0), 1, 255)


def _dct_matrix(device):
    n = 8
    D = np.zeros((n, n))
    for k in range(n):
        a = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            D[k, i] = a * math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    return torch.tensor(D, dtype=torch.float32, device=device)


def _blockwise(ch, fn):
    """ch: [B,H,W] with H,W multiples of 8; apply fn to [B,nh,nw,8,8] blocks."""
    B, H, W = ch.shape
    blk = ch.reshape(B, H // 8, 8, W // 8, 8).permute(0, 1, 3, 2, 4)
    out = fn(blk)
    return out.permute(0, 1, 3, 2, 4).reshape(B, H, W)


def jpeg_simulate(x, quality):
    """Baseline JPEG round trip on [B,3,H,W] in [0,1]; H, W multiples of 16."""
    dev = x.device
    D = _dct_matrix(dev)
    v = torch.round(x * 255.0)
    R, G, Bc = v[:, 0], v[:, 1], v[:, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * Bc
    Cb = -0.168736 * R - 0.331264 * G + 0.5 * Bc + 128.0
    Cr = 0.5 * R - 0.418688 * G - 0.081312 * Bc + 128.0
    Cb = F.avg_pool2d(Cb[:, None], 2)[:, 0]
    Cr = F.avg_pool2d(Cr[:, None], 2)[:, 0]
    qy = torch.tensor(_q_table(_LUMA_Q, quality), dtype=torch.float32, device=dev)
    qc = torch.tensor(_q_table(_CHROMA_Q, quality), dtype=torch.float32, device=dev)

    def codec(q):
        def f(blk):
            c = D @ (blk - 128.0) @ D.T
            c = torch.round(c / q) * q
            return D.T @ c @ D + 128.0
        return f

    Y = _blockwise(Y, codec(qy))
    Cb = _blockwise(Cb, codec(qc))
    Cr = _blockwise(Cr, codec(qc))
    Cb = F.interpolate(Cb[:, None], scale_factor=2, mode="bilinear", align_corners=False)[:, 0]
    Cr = F.interpolate(Cr[:, None], scale_factor=2, mode="bilinear", align_corners=False)[:, 0]
    R = Y + 1.402 * (Cr - 128.0)
    G = Y - 0.344136 * (Cb - 128.0) - 0.714136 * (Cr - 128.0)
    Bc = Y + 1.772 * (Cb - 128.0)
    out = torch.stack([R, G, Bc], 1)
    return torch.round(out).clamp(0, 255) / 255.0


# ----------------------------------------------------------------------------
# procedural textures (numpy, seeded)
# ----------------------------------------------------------------------------

def plasma_fractal(rng, mapsize=256, wibbledecay=3.0):
    """Diamond-square fractal in [0, 1], as used by ImageNet-C fog."""
    maparray = np.zeros((mapsize, mapsize), dtype=np.float64)
    stepsize = mapsize
    wibble = 100.0

    def wibbledmean(a):
        return a / 4 + wibble * rng.uniform(-wibble, wibble, a.shape)

    while stepsize >= 2:
        cornerref = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        squareaccum = cornerref + np.roll(cornerref, shift=-1, axis=0)
        squareaccum = squareaccum + np.roll(squareaccum, shift=-1, axis=1)
        maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(squareaccum)
        drgrid = maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize]
        ulgrid = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        ltsum = drgrid + np.roll(drgrid, 1, axis=0) + ulgrid + np.roll(ulgrid, -1, axis=1)
        maparray[0:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(ltsum)
        ttsum = drgrid + np.roll(drgrid, 1, axis=1) + ulgrid + np.roll(ulgrid, -1, axis=0)
        maparray[stepsize // 2:mapsize:stepsize, 0:mapsize:stepsize] = wibbledmean(ttsum)
        stepsize //= 2
        wibble /= wibbledecay
    maparray -= maparray.min()
    return maparray / maparray.max()


_FROST_CACHE = {}


def frost_textures(device, n=6, size=448):
    """Six procedural frost textures, [n,3,size,size] in [0,1], fixed seeds."""
    key = str(device)
    if key in _FROST_CACHE:
        return _FROST_CACHE[key]
    texs = []
    for k in range(n):
        rng = np.random.default_rng(1000 + k)
        haze = plasma_fractal(rng, 512, 1.8)[:size, :size]
        img = np.zeros((size, size), dtype=np.float64)
        # branched ice dendrites: random walks with side branches
        for _ in range(140):
            y, x = rng.uniform(0, size, 2)
            ang = rng.uniform(0, 2 * np.pi)
            length = rng.uniform(15, 90)
            depth_stack = [(y, x, ang, length, 0)]
            while depth_stack:
                y0, x0, a0, L, d = depth_stack.pop()
                t = np.linspace(0, L, int(L * 2) + 2)
                jitter = np.cumsum(rng.normal(0, 0.04, t.shape))
                ys = (y0 + t * np.sin(a0 + jitter)).astype(int)
                xs = (x0 + t * np.cos(a0 + jitter)).astype(int)
                ok = (ys >= 0) & (ys < size) & (xs >= 0) & (xs < size)
                np.add.at(img, (ys[ok], xs[ok]), rng.uniform(0.5, 1.0))
                if d < 2:
                    for _ in range(rng.integers(2, 5)):
                        f = rng.uniform(0.2, 0.9)
                        depth_stack.append((y0 + f * L * np.sin(a0), x0 + f * L * np.cos(a0),
                                            a0 + rng.choice([-1, 1]) * rng.uniform(0.6, 1.2),
                                            L * rng.uniform(0.25, 0.5), d + 1))
        t_img = torch.tensor(img, dtype=torch.float32)
        crystals = gaussian_blur2d(t_img, 0.8)
        crystals = crystals / (crystals.quantile(0.995) + 1e-6)
        glow = gaussian_blur2d(t_img, 4.0)
        glow = glow / (glow.max() + 1e-6)
        base = torch.tensor(haze, dtype=torch.float32)
        lum = (0.25 + 0.35 * base + 0.6 * crystals.clamp(0, 1) + 0.3 * glow).clamp(0, 1)
        tint = torch.tensor([0.86, 0.93, 1.0]).view(3, 1, 1)
        texs.append((lum[None] * tint).clamp(0, 1))
    T = torch.stack(texs).to(device)
    _FROST_CACHE[key] = T
    return T


# ----------------------------------------------------------------------------
# corruption functions: f(x[B,3,H,W], severity, seeds[list of int]) -> [B,3,H,W]
# ----------------------------------------------------------------------------

def gaussian_noise(x, s, seeds):
    c = [0.08, 0.12, 0.18, 0.26, 0.38][s - 1]
    n = torch.stack([torch.randn(x.shape[1:], generator=_gen(sd, x.device), device=x.device) for sd in seeds])
    return x + n * c


def shot_noise(x, s, seeds):
    c = [60, 25, 12, 5, 3][s - 1]
    out = [torch.poisson(x[i] * c, generator=_gen(sd, x.device)) / c for i, sd in enumerate(seeds)]
    return torch.stack(out)


def impulse_noise(x, s, seeds):
    c = [0.03, 0.06, 0.09, 0.17, 0.27][s - 1]
    u = torch.stack([torch.rand(x.shape[1:], generator=_gen(sd, x.device), device=x.device) for sd in seeds])
    out = torch.where(u < c / 2, torch.ones_like(x), x)
    return torch.where((u >= c / 2) & (u < c), torch.zeros_like(x), out)


def speckle_noise(x, s, seeds):
    c = [0.15, 0.2, 0.35, 0.45, 0.6][s - 1]
    n = torch.stack([torch.randn(x.shape[1:], generator=_gen(sd, x.device), device=x.device) for sd in seeds])
    return x + x * n * c


def gaussian_blur(x, s, seeds):
    c = [1, 2, 3, 4, 6][s - 1]
    return gaussian_blur2d(x, c)


def _disk_kernel(radius, alias_blur, device):
    if radius <= 8:
        L = np.arange(-8, 8 + 1)
        ks = 3
    else:
        L = np.arange(-radius, radius + 1)
        ks = 5
    X, Y = np.meshgrid(L, L)
    disk = ((X ** 2 + Y ** 2) <= radius ** 2).astype(np.float32)
    disk /= disk.sum()
    t = torch.tensor(disk, device=device)
    # small Gaussian on the kernel (cv2.GaussianBlur ksize=ks, reflect101); reflect is close enough
    t = gaussian_blur2d(t, alias_blur, truncate=(ks // 2) / max(alias_blur, 1e-6))
    return t / t.sum()


def defocus_blur(x, s, seeds):
    c = [(3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5)][s - 1]
    k = _disk_kernel(c[0], c[1], x.device)
    p = k.shape[-1] // 2
    xp = F.pad(x, (p, p, p, p), mode="reflect")
    w = k[None, None].repeat(3, 1, 1, 1)
    return F.conv2d(xp, w, groups=3)


def glass_blur(x, s, seeds):
    c = [(0.7, 1, 2), (0.9, 2, 1), (1, 2, 3), (1.1, 3, 2), (1.5, 4, 2)][s - 1]
    sigma, d, iters = c
    H, W = x.shape[-2:]
    out = torch.round(gaussian_blur2d(x, sigma).clamp(0, 1) * 255) / 255
    res = []
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij")
    for i, sd in enumerate(seeds):
        g = _gen(sd, x.device)
        img = out[i]
        for _ in range(iters):
            off = torch.randint(-d, d, (2, H, W), generator=g, device=x.device)
            inner = (yy >= d) & (yy < H - d) & (xx >= d) & (xx < W - d)
            sy = torch.where(inner, (yy + off[0]).clamp(0, H - 1), yy)
            sx = torch.where(inner, (xx + off[1]).clamp(0, W - 1), xx)
            img = img[:, sy, sx]
        res.append(img)
    return gaussian_blur2d(torch.stack(res), sigma)


def motion_blur(x, s, seeds):
    c = [(10, 3), (15, 5), (15, 8), (15, 12), (20, 15)][s - 1]
    out = []
    for i, sd in enumerate(seeds):
        ang = float(np.random.default_rng(sd).uniform(-45, 45))
        out.append(motion_blur_img(x[i], c[0], c[1], ang))
    return torch.stack(out)


def zoom_blur(x, s, seeds):
    c = [np.arange(1, 1.11, 0.01), np.arange(1, 1.16, 0.01), np.arange(1, 1.21, 0.02),
         np.arange(1, 1.26, 0.02), np.arange(1, 1.31, 0.03)][s - 1]
    acc = torch.zeros_like(x)
    for z in c:
        acc += clipped_zoom(x, float(z))
    return (x + acc) / (len(c) + 1)


def snow(x, s, seeds):
    c = [(0.1, 0.3, 3, 0.5, 10, 4, 0.8), (0.2, 0.3, 2, 0.5, 12, 4, 0.7),
         (0.55, 0.3, 4, 0.9, 12, 8, 0.7), (0.55, 0.3, 4.5, 0.85, 12, 8, 0.65),
         (0.55, 0.3, 2.5, 0.85, 12, 12, 0.55)][s - 1]
    H, W = x.shape[-2:]
    out = []
    for i, sd in enumerate(seeds):
        g = _gen(sd, x.device)
        layer = torch.randn((1, 1, H, W), generator=g, device=x.device) * c[1] + c[0]
        layer = clipped_zoom(layer, c[2])[0]
        layer = torch.where(layer < c[3], torch.zeros_like(layer), layer).clamp(0, 1)
        ang = float(np.random.default_rng(sd).uniform(-135, -45))
        layer = motion_blur_img(layer, c[4], c[5], ang)
        layer = torch.round(layer.clamp(0, 1) * 255) / 255
        img = x[i]
        gray = _rgb_to_gray(img[None])[0]
        img = c[6] * img + (1 - c[6]) * torch.maximum(img, gray * 1.5 + 0.5)
        out.append(img + layer + torch.flip(layer, dims=(-2, -1)))
    return torch.stack(out)


def frost(x, s, seeds):
    c = [(1, 0.4), (0.8, 0.6), (0.7, 0.7), (0.65, 0.7), (0.6, 0.75)][s - 1]
    T = frost_textures(x.device)
    H, W = x.shape[-2:]
    S = T.shape[-1]
    out = []
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        k = int(rng.integers(0, T.shape[0]))
        ty, tx = int(rng.integers(0, S - H)), int(rng.integers(0, S - W))
        out.append(c[0] * x[i] + c[1] * T[k, :, ty:ty + H, tx:tx + W])
    return torch.stack(out)


def fog(x, s, seeds):
    c = [(1.5, 2), (2.0, 2), (2.5, 1.7), (2.5, 1.5), (3.0, 1.4)][s - 1]
    H, W = x.shape[-2:]
    out = []
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        pf = torch.tensor(plasma_fractal(rng, 256, c[1])[:H, :W], dtype=torch.float32, device=x.device)
        mx = x[i].max()
        img = x[i] + c[0] * pf[None]
        out.append(img * mx / (mx + c[0]))
    return torch.stack(out)


def brightness(x, s, seeds):
    c = [0.1, 0.2, 0.3, 0.4, 0.5][s - 1]
    return _brightness_hsv(x, c)


def saturate(x, s, seeds):
    c = [(0.3, 0), (0.1, 0), (2, 0), (5, 0.1), (20, 0.2)][s - 1]
    return _saturate_hsv(x, c[0], c[1])


def contrast(x, s, seeds):
    c = [0.4, 0.3, 0.2, 0.1, 0.05][s - 1]
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return (x - m) * c + m


def _affine_from_points(src, dst):
    """2x3 affine A with A @ [p, 1] = q for three point pairs (cv2.getAffineTransform)."""
    Ms = np.concatenate([src, np.ones((3, 1))], 1)
    return np.linalg.solve(Ms, dst).T


def elastic_transform(x, s, seeds):
    c = [(244 * 2, 244 * 0.7, 244 * 0.1), (244 * 2, 244 * 0.08, 244 * 0.2),
         (244 * 0.05, 244 * 0.01, 244 * 0.02), (244 * 0.07, 244 * 0.01, 244 * 0.02),
         (244 * 0.12, 244 * 0.01, 244 * 0.02)][s - 1]
    B, C, H, W = x.shape
    dev = x.device
    out = []
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")

    def sample(img, src_x, src_y):
        gx = 2 * src_x / (W - 1) - 1
        gy = 2 * src_y / (H - 1) - 1
        grid = torch.stack([gx, gy], -1)[None]
        return F.grid_sample(img[None], grid, mode="bilinear", padding_mode="reflection", align_corners=True)[0]

    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        center = np.float32([W, H]) // 2
        sq = min(H, W) // 3
        pts1 = np.float64([center + sq, [center[0] + sq, center[1] - sq], center - sq])
        pts2 = pts1 + rng.uniform(-c[2], c[2], size=pts1.shape)
        A = _affine_from_points(pts1, pts2)          # maps src -> dst (x, y)
        A3 = np.vstack([A, [0, 0, 1]])
        Ainv = np.linalg.inv(A3)
        Ai = torch.tensor(Ainv, dtype=torch.float32, device=dev)
        sx = Ai[0, 0] * xs + Ai[0, 1] * ys + Ai[0, 2]
        sy = Ai[1, 0] * xs + Ai[1, 1] * ys + Ai[1, 2]
        img = sample(x[i], sx, sy)
        g = _gen(sd, dev)
        u = torch.rand((2, H, W), generator=g, device=dev) * 2 - 1
        dxy = gaussian_blur2d(u, c[1], truncate=3.0) * c[0]
        img = sample(img, xs + dxy[0], ys + dxy[1])
        out.append(img)
    return torch.stack(out)


def pixelate(x, s, seeds):
    c = [0.6, 0.5, 0.4, 0.3, 0.25][s - 1]
    H, W = x.shape[-2:]
    small = F.adaptive_avg_pool2d(x, (int(H * c), int(W * c)))
    return F.interpolate(small, size=(H, W), mode="nearest")


def jpeg_compression(x, s, seeds):
    q = [25, 18, 15, 10, 7][s - 1]
    return jpeg_simulate(x, q)


def spatter(x, s, seeds):
    c = [(0.65, 0.3, 4, 0.69, 0.6, 0), (0.65, 0.3, 3, 0.68, 0.6, 0), (0.65, 0.3, 2, 0.68, 0.5, 0),
         (0.65, 0.3, 1, 0.65, 1.5, 1), (0.67, 0.4, 1, 0.65, 1.5, 1)][s - 1]
    H, W = x.shape[-2:]
    out = []
    for i, sd in enumerate(seeds):
        g = _gen(sd, x.device)
        liquid = torch.randn((H, W), generator=g, device=x.device) * c[1] + c[0]
        liquid = gaussian_blur2d(liquid, c[2])
        m = (liquid > c[3]).float()
        m = gaussian_blur2d(m, c[4])
        if c[5] == 0:   # water droplets: lighten and blur under the droplet mask
            m = m.clamp(0, 1)[None]
            under = gaussian_blur2d(x[i], 2.0)
            water = torch.tensor([238, 238, 175], dtype=torch.float32, device=x.device).view(3, 1, 1) / 255
            img = x[i] * (1 - m) + m * (0.6 * under + 0.4 * water)
        else:           # mud
            m = torch.where(m < 0.8, torch.zeros_like(m), m)[None]
            color = torch.tensor([63, 42, 20], dtype=torch.float32, device=x.device).view(3, 1, 1) / 255
            img = x[i] * (1 - m) + color * m
        out.append(img)
    return torch.stack(out)


# ----------------------------------------------------------------------------
# extra training-only shift families (used only to fit label-free estimators)
# ----------------------------------------------------------------------------

def _per_image(x, seeds, fn):
    return torch.stack([fn(x[i], _gen(sd, x.device), np.random.default_rng(sd)) for i, sd in enumerate(seeds)])


def plasma_noise(x, s, seeds):
    c = [0.15, 0.25, 0.35, 0.5, 0.7][s - 1]
    H, W = x.shape[-2:]

    def f(img, g, rng):
        pf = torch.tensor(plasma_fractal(rng, 256, 1.75)[:H, :W], dtype=torch.float32, device=x.device)
        pc = torch.tensor(plasma_fractal(rng, 256, 1.75)[:H, :W], dtype=torch.float32, device=x.device)
        return img + c * (pf - 0.5)[None] + 0.5 * c * (pc - 0.5)[None] * torch.tensor([1.0, -0.5, -0.5], device=x.device).view(3, 1, 1)
    return _per_image(x, seeds, f)


def checkerboard_cutout(x, s, seeds):
    c = [(48, 0.15), (40, 0.25), (32, 0.35), (24, 0.45), (16, 0.5)][s - 1]   # cell size, fraction of cells removed
    H, W = x.shape[-2:]

    def f(img, g, rng):
        cell = c[0]
        oy, ox = int(rng.integers(0, cell)), int(rng.integers(0, cell))
        yy = (torch.arange(H, device=x.device) + oy) // cell
        xx = (torch.arange(W, device=x.device) + ox) // cell
        ny, nx = int(yy.max()) + 1, int(xx.max()) + 1
        drop = torch.rand((ny, nx), generator=g, device=x.device) < c[1]
        m = drop[yy][:, xx].float()[None]
        return img * (1 - m) + 0.5 * m
    return _per_image(x, seeds, f)


def single_freq_grating(x, s, seeds):
    c = [0.08, 0.14, 0.2, 0.28, 0.38][s - 1]
    H, W = x.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device, dtype=torch.float32),
                            torch.arange(W, device=x.device, dtype=torch.float32), indexing="ij")

    def f(img, g, rng):
        freq = rng.uniform(4, 40) / W
        th = rng.uniform(0, np.pi)
        ph = rng.uniform(0, 2 * np.pi)
        wave = torch.sin(2 * np.pi * freq * (np.cos(th) * xx + np.sin(th) * yy) + ph)
        return img + c * wave[None]
    return _per_image(x, seeds, f)


def concentric_sine(x, s, seeds):
    c = [0.1, 0.16, 0.22, 0.3, 0.4][s - 1]
    H, W = x.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device, dtype=torch.float32),
                            torch.arange(W, device=x.device, dtype=torch.float32), indexing="ij")

    def f(img, g, rng):
        cy, cx = rng.uniform(0, H), rng.uniform(0, W)
        period = rng.uniform(6, 30)
        r = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        return img + c * torch.sin(2 * np.pi * r / period)[None]
    return _per_image(x, seeds, f)


def _discs(H, W, n, rmin, rmax, g, device):
    yy, xx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                            torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    cy = torch.rand(n, generator=g, device=device) * H
    cx = torch.rand(n, generator=g, device=device) * W
    r = rmin + torch.rand(n, generator=g, device=device) * (rmax - rmin)
    d2 = (yy[None] - cy.view(-1, 1, 1)) ** 2 + (xx[None] - cx.view(-1, 1, 1)) ** 2
    soft = torch.clamp(1.0 - torch.sqrt(d2) / r.view(-1, 1, 1), 0, 1)
    return soft.amax(0)


def sparkles(x, s, seeds):
    c = [(40, 1.0, 3.0), (80, 1.0, 3.5), (140, 1.5, 4.0), (220, 1.5, 4.5), (320, 2.0, 5.0)][s - 1]
    H, W = x.shape[-2:]

    def f(img, g, rng):
        m = torch.clamp(_discs(H, W, c[0], c[1], c[2], g, x.device) * 2.0, 0, 1)[None]
        return img * (1 - m) + m
    return _per_image(x, seeds, f)


def inverse_sparkles(x, s, seeds):
    c = [(20, 3.0, 8.0), (35, 4.0, 10.0), (50, 5.0, 12.0), (70, 6.0, 14.0), (90, 7.0, 16.0)][s - 1]
    H, W = x.shape[-2:]

    def f(img, g, rng):
        m = torch.clamp(_discs(H, W, c[0], c[1], c[2], g, x.device) * 1.5, 0, 1)[None]
        return img * (1 - m)
    return _per_image(x, seeds, f)


def brownish_noise(x, s, seeds):
    c = [0.06, 0.1, 0.15, 0.2, 0.28][s - 1]
    H, W = x.shape[-2:]
    fy = torch.fft.fftfreq(H, device=x.device).view(-1, 1)
    fx = torch.fft.rfftfreq(W, device=x.device).view(1, -1)
    amp = 1.0 / torch.sqrt(fy ** 2 + fx ** 2).clamp_min(1.0 / max(H, W))   # 1/f amplitude (1/f^2 power)
    amp[0, 0] = 0.0

    def f(img, g, rng):
        n = torch.randn((3, H, W), generator=g, device=x.device)
        n = torch.fft.irfft2(torch.fft.rfft2(n) * amp, s=(H, W))
        n = n / n.std().clamp_min(1e-8)
        return img + c * n
    return _per_image(x, seeds, f)


def posterize(x, s, seeds):
    bits = [4, 3, 3, 2, 2][s - 1]
    jitter = [0.0, 0.0, 0.05, 0.05, 0.1][s - 1]
    levels = 2 ** bits - 1

    def f(img, g, rng):
        y = img + jitter * (torch.rand(img.shape, generator=g, device=x.device) - 0.5)
        return torch.round(y.clamp(0, 1) * levels) / levels
    return _per_image(x, seeds, f)


CORRUPTION_FNS = {
    "gaussian_noise": gaussian_noise, "shot_noise": shot_noise, "impulse_noise": impulse_noise,
    "defocus_blur": defocus_blur, "glass_blur": glass_blur, "motion_blur": motion_blur,
    "zoom_blur": zoom_blur, "snow": snow, "frost": frost, "fog": fog, "brightness": brightness,
    "contrast": contrast, "elastic_transform": elastic_transform, "pixelate": pixelate,
    "jpeg_compression": jpeg_compression,
    "speckle_noise": speckle_noise, "gaussian_blur": gaussian_blur, "spatter": spatter,
    "saturate": saturate,
    "plasma_noise": plasma_noise, "checkerboard_cutout": checkerboard_cutout,
    "single_freq_grating": single_freq_grating, "concentric_sine": concentric_sine,
    "sparkles": sparkles, "inverse_sparkles": inverse_sparkles, "brownish_noise": brownish_noise,
    "posterize": posterize,
}


@torch.no_grad()
def corrupt(x, name, severity, indices, base_seed=0):
    """x: float [B,3,H,W] in [0,1]; indices: global image indices (for seeding).
    Returns 8-bit-quantized float images in [0,1]."""
    if severity == 0:
        return x
    seeds = [image_seed(base_seed, name, severity, int(i)) for i in indices]
    y = CORRUPTION_FNS[name](x, severity, seeds)
    return torch.round(y.clamp(0, 1) * 255.0) / 255.0
