"""
R&D дослідження етапів фільтрації та корекції кольору цифрових зображень
для виділення ознак об'єкта ідентифікації (русло р. Дніпро та Труханів острів, м. Київ)
на різночасових супутникових знімках Sentinel-2 (2020) та Landsat-7 (2001)
"""

import os
import random
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --- Попереднє вирівнювання гістограми яскравості ---

def histogram_equalization(img_bgr: np.ndarray) -> np.ndarray:
    """Вирівнювання гістограми яскравості у просторі YCrCb по каналу Y."""
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    ycrcb_eq = cv2.merge([y_eq, cr, cb])
    return cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)


# --- Корекція кольору ---

def shades_of_gray(img_rgb: np.ndarray) -> np.ndarray:
    """Відтінки сірого"""
    s = (img_rgb[:, :, 0].astype(np.uint16) +
         img_rgb[:, :, 1].astype(np.uint16) +
         img_rgb[:, :, 2].astype(np.uint16)) // 3
    return s.astype(np.uint8)


def serpia(img_rgb: np.ndarray, depth: int = 20) -> np.ndarray:
    """Сепія"""
    s = (img_rgb[:, :, 0].astype(np.uint16) +
         img_rgb[:, :, 1].astype(np.uint16) +
         img_rgb[:, :, 2].astype(np.uint16)) // 3
    r = np.minimum(255, s + depth * 2).astype(np.uint8)
    g = np.minimum(255, s + depth).astype(np.uint8)
    bl = np.minimum(255, s).astype(np.uint8)
    sepia_rgb = np.stack([r, g, bl], axis=-1)
    return cv2.cvtColor(sepia_rgb, cv2.COLOR_RGB2GRAY)


def negative(img_rgb: np.ndarray) -> np.ndarray:
    """Негатив"""
    return cv2.cvtColor(255 - img_rgb, cv2.COLOR_RGB2GRAY)


def noise(img_rgb: np.ndarray, factor: int = 25) -> np.ndarray:
    """Зашумлення з фіксованим seed"""
    random.seed(42)
    h, w = img_rgb.shape[:2]
    rand_grid = np.empty((h, w), dtype=np.int16)
    for i in range(w):
        for j in range(h):
            rand_grid[j, i] = random.randint(-factor, factor)

    noisy_rgb = np.clip(img_rgb.astype(np.int16) + rand_grid[:, :, None], 0, 255).astype(np.uint8)
    return cv2.cvtColor(noisy_rgb, cv2.COLOR_RGB2GRAY)


def brightness_change(img_rgb: np.ndarray, factor: int = 30) -> np.ndarray:
    """Зміна яскравості"""
    bright_rgb = np.clip(img_rgb.astype(np.int16) + factor, 0, 255).astype(np.uint8)
    return cv2.cvtColor(bright_rgb, cv2.COLOR_RGB2GRAY)


def monochrome(img_rgb: np.ndarray, factor: int = 75) -> np.ndarray:
    """Монохромне бінарне зображення"""
    threshold = ((255 + factor) // 2) * 3
    s = (img_rgb[:, :, 0].astype(np.uint16) +
         img_rgb[:, :, 1].astype(np.uint16) +
         img_rgb[:, :, 2].astype(np.uint16))
    return np.where(s > threshold, 255, 0).astype(np.uint8)


# --- Фільтрація зображень ---

def filter2d_averaging(img: np.ndarray) -> np.ndarray:
    kernel = np.ones((5, 5), np.float32) / 25
    return cv2.filter2D(img, -1, kernel)


def blur_smoothing(img: np.ndarray) -> np.ndarray:
    return cv2.blur(img, (5, 5))


def gaussian_blur_filter(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, (5, 5), 0)


def median_blur_filter(img: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(img, 5)


def bilateral_filter(img: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(img, 9, 75, 75)


def pil_sharpness_enhance(img: np.ndarray, factor: float = 2.0) -> np.ndarray:
    pil_im = Image.fromarray(img)
    enhancer = ImageEnhance.Sharpness(pil_im)
    return np.array(enhancer.enhance(factor))


# --- Допоміжна логіка ---

def extract_roi(img_bgr: np.ndarray, y1_frac: float, y2_frac: float,
                x1_frac: float, x2_frac: float, size: tuple = (400, 400)) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    crop = img_bgr[int(h * y1_frac):int(h * y2_frac), int(w * x1_frac):int(w * x2_frac)]
    return cv2.resize(crop, size, interpolation=cv2.INTER_AREA)


def apply_color_correction(roi_bgr: np.ndarray, method: str) -> np.ndarray:
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    if method == "Grayscale":
        return shades_of_gray(roi_rgb)
    if method == "Sepia":
        return serpia(roi_rgb, depth=20)
    if method == "Negative":
        return negative(roi_rgb)
    if method == "Noise":
        return noise(roi_rgb, factor=25)
    if method == "Brightness":
        return brightness_change(roi_rgb, factor=30)
    if method == "Monochrome":
        return monochrome(roi_rgb, factor=75)
    raise ValueError(f"Невідомий метод корекції кольору: {method}")


def apply_filter(gray_img: np.ndarray, flt_name: str) -> np.ndarray:
    if flt_name == "Filter2D_Avg":
        return filter2d_averaging(gray_img)
    if flt_name == "Blur":
        return blur_smoothing(gray_img)
    if flt_name == "GaussianBlur":
        return gaussian_blur_filter(gray_img)
    if flt_name == "MedianBlur":
        return median_blur_filter(gray_img)
    if flt_name == "Bilateral":
        return bilateral_filter(gray_img)
    if flt_name == "Sharp2":
        return pil_sharpness_enhance(gray_img, factor=2.0)
    raise ValueError(f"Невідомий фільтр: {flt_name}")


# --- Парне порівняння та окрема функція візуалізації ---

def compute_sift_ransac(
    img1: np.ndarray,
    img2: np.ndarray,
    sift: cv2.SIFT,
    flann: cv2.FlannBasedMatcher,
) -> dict:
    """Обчислює метрики SIFT + FLANN + RANSAC один раз і повертає дані разом із точками для малювання"""
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    kps_s2 = len(kp1) if kp1 is not None else 0
    kps_l7 = len(kp2) if kp2 is not None else 0

    if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
        return {
            "kps_s2": kps_s2, "kps_l7": kps_l7, "lowe_good": 0,
            "ransac_inliers": 0, "inlier_ratio": 0.0,
            "mean_reproj_err": float("inf"), "match_score": 0.0,
            "kp1": kp1, "kp2": kp2, "draw_matches": [],
        }

    matches = flann.knnMatch(des1, des2, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]

    inliers_count = 0
    mean_err = float("inf")
    draw_matches = []

    if len(good) >= 4:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        cv2.setRNGSeed(42)
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if mask is not None and H is not None:
            inlier_mask = mask.ravel().astype(bool)
            inliers_count = int(np.sum(inlier_mask))
            draw_matches = [m for m, keep in zip(good, inlier_mask) if keep]
            if inliers_count > 0:
                proj_pts = cv2.perspectiveTransform(src_pts[inlier_mask], H)
                errs = np.linalg.norm(dst_pts[inlier_mask] - proj_pts, axis=2).ravel()
                mean_err = float(np.mean(errs))

    inlier_ratio = (100.0 * inliers_count / len(good)) if len(good) > 0 else 0.0

    # Збалансований індекс: логарифм інлаєрів + квадрат точності + штраф за похибку
    if inliers_count >= 4 and np.isfinite(mean_err):
        match_score = float(np.log1p(inliers_count) * ((inlier_ratio / 100.0) ** 2) / (1.0 + mean_err))
    else:
        match_score = 0.0

    return {
        "kps_s2": kps_s2,
        "kps_l7": kps_l7,
        "lowe_good": len(good),
        "ransac_inliers": inliers_count,
        "inlier_ratio": inlier_ratio,
        "mean_reproj_err": mean_err,
        "match_score": match_score,
        "kp1": kp1,
        "kp2": kp2,
        "draw_matches": draw_matches,
    }


def save_match_visualization(rec: dict, out_path: str, title: str) -> None:
    """Зберігає візуалізацію зіставлення за вже обчисленими даними"""
    vis = cv2.drawMatches(
        rec["s2_feat"], rec["kp1"],
        rec["l7_feat"], rec["kp2"],
        rec["draw_matches"], None,
        matchColor=(0, 255, 0), singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    plt.figure(figsize=(10, 5))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.title(
        f"{title}\nLowe: {rec['lowe_good']} | RANSAC: {rec['ransac_inliers']} "
        f"({rec['inlier_ratio']:.1f}%) | Err: {rec['mean_reproj_err']:.2f}px | Score: {rec['match_score']:.3f}"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    s2_full = cv2.imread(os.path.join(base_dir, "data", "kyiv_sentinel2.jpg"))
    l7_full = cv2.imread(os.path.join(base_dir, "data", "kyiv_landsat7.jpg"))
    if s2_full is None or l7_full is None:
        raise FileNotFoundError("Не знайдено вхідні супутникові зображення у папці data/")

    s2_roi = histogram_equalization(extract_roi(s2_full, 0.22, 0.62, 0.36, 0.68, size=(400, 400)))
    l7_roi = histogram_equalization(extract_roi(l7_full, 0.12, 0.88, 0.22, 0.78, size=(400, 400)))

    cv2.imwrite(os.path.join(results_dir, "roi_sentinel2.jpg"), s2_roi)
    cv2.imwrite(os.path.join(results_dir, "roi_landsat7.jpg"), l7_roi)

    sift = cv2.SIFT_create()
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))

    color_methods = ["Grayscale", "Sepia", "Negative", "Noise", "Brightness", "Monochrome"]
    filter_methods = ["Filter2D_Avg", "Blur", "GaussianBlur", "MedianBlur", "Bilateral", "Sharp2"]

    print("\n--- Оцінка усіх 36 комбінацій за парним зіставленням (Sentinel-2 vs Landsat-7) ---")
    print(
        f"{'Корекція':<10} | {'Фільтр':<13} | {'SIFT S2/L7':<11} | {'Lowe':<6} | "
        f"{'RANSAC':<6} | {'Точність(%)':<11} | {'Похибка(px)':<11} | {'MatchScore'}"
    )
    print("-" * 105)

    records = []
    fig, axes = plt.subplots(len(color_methods), len(filter_methods), figsize=(18, 18))

    for r, cm in enumerate(color_methods):
        s2_base_c = apply_color_correction(s2_roi, cm)
        l7_base_c = apply_color_correction(l7_roi, cm)

        for c, fm in enumerate(filter_methods):
            s2_feat = apply_filter(s2_base_c, fm)
            l7_feat = apply_filter(l7_base_c, fm)

            # Єдиний розрахунок метрик і збереження результатів у records
            res = compute_sift_ransac(s2_feat, l7_feat, sift, flann)
            records.append({
                "color": cm,
                "filter": fm,
                "s2_feat": s2_feat,
                "l7_feat": l7_feat,
                **res,
            })

            err_str = f"{res['mean_reproj_err']:.2f}" if np.isfinite(res["mean_reproj_err"]) else "inf"
            kps_str = f"{res['kps_s2']}/{res['kps_l7']}"
            print(
                f"{cm:<10} | {fm:<13} | {kps_str:<11} | {res['lowe_good']:<6} | "
                f"{res['ransac_inliers']:<6} | {res['inlier_ratio']:<11.2f} | "
                f"{err_str:<11} | {res['match_score']:.3f}"
            )

            ax = axes[r, c]
            ax.imshow(s2_feat, cmap="gray")
            ax.set_title(f"{cm}+{fm}\nInliers={res['ransac_inliers']} ({res['inlier_ratio']:.0f}%)", fontsize=8)
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "rd_filters_matrix.png"), dpi=140)
    plt.close()

    valid_records = [x for x in records if x["ransac_inliers"] >= 8]
    if len(valid_records) < 4:
        valid_records = records

    ranked = sorted(
        valid_records,
        key=lambda x: (x["match_score"], x["ransac_inliers"], x["inlier_ratio"]),
        reverse=True,
    )
    top_combos = ranked[:4]

    print("\n--- ТОП-4 комбінації за якістю геометричного зіставлення об'єкта ---")
    print(f"{'Місце':<6} | {'Комбінація':<26} | {'Lowe':<6} | {'RANSAC':<6} | {'Точність(%)':<12} | {'Похибка(px)':<12} | {'MatchScore'}")
    print("-" * 98)

    fig, axes = plt.subplots(len(top_combos), 2, figsize=(9, 4 * len(top_combos)))
    for idx, rec in enumerate(top_combos):
        cm = rec["color"]
        fm = rec["filter"]
        combo_name = f"{cm} + {fm}"

        out_match = os.path.join(results_dir, f"match_top{idx + 1}_{cm}_{fm}.png")
        save_match_visualization(rec, out_match, f"Top {idx + 1}: {combo_name}")

        err_str = f"{rec['mean_reproj_err']:.2f}" if np.isfinite(rec["mean_reproj_err"]) else "inf"
        print(
            f"{idx + 1:<6} | {combo_name:<26} | {rec['lowe_good']:<6} | {rec['ransac_inliers']:<6} | "
            f"{rec['inlier_ratio']:<12.2f} | {err_str:<12} | {rec['match_score']:.3f}"
        )

        axes[idx, 0].imshow(rec["s2_feat"], cmap="gray")
        axes[idx, 0].set_title(f"Sentinel-2: {combo_name}")
        axes[idx, 1].imshow(rec["l7_feat"], cmap="gray")
        axes[idx, 1].set_title(f"Landsat-7: {combo_name}")
        axes[idx, 0].axis("off")
        axes[idx, 1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "top_combinations_comparison.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()