from pathlib import Path
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks as signal_find_peaks

try:
    from skimage.segmentation import watershed as skimage_watershed
except ImportError:
    skimage_watershed = None


DEFAULT_IMAGE = "jpg.jfif"
WIDTH = 1200  # уменьшаем изображение, чтобы K-Means и MeanShift работали быстрее

# Параметры для сравнения в первом варианте Watershed:
# (block, C, min_distance, area)
PARAMS_WATERSHED_1 = [
    (101, 10, 50, 100),
    (101, 10, 20, 100),
    (301, 10, 80, 500),
    (301, 10, 120, 500),
]

# Параметры для сравнения во втором варианте Watershed:
# (доля максимума distance_transform, число итераций opening, итерации dilate)
PARAMS_WATERSHED_2 = [
    (0.7, 2, 3),
    (0.4, 2, 3),
    (0.2, 2, 3),
    (0.002, 2, 3),
]

# Начальные выбранные параметры для итогового отображения.
# После просмотра сравнительных окон можно поменять их на лучшие для своего изображения.
BEST_WATERSHED_1 = (301, 10, 120, 500)
BEST_WATERSHED_2 = (0.2, 2, 3)


def load_image():
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1]).expanduser()
    else:
        image_path = Path(__file__).resolve().parent / DEFAULT_IMAGE

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Не найден файл изображения: {image_path}\n"
            f"Положи {DEFAULT_IMAGE} рядом с файлом lab3_edited.py "
            "или передай полный путь к изображению при запуске."
        )

    # cv2.imread() на Windows может не читать пути с кириллицей.
    # Читаем файл средствами Python, а затем декодируем байты через OpenCV.
    try:
        image_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    except OSError as error:
        raise OSError(
            f"Не удалось прочитать файл изображения: {image_path}. "
            "Проверь права доступа и целостность файла."
        ) from error

    if image is None:
        raise ValueError(
            f"Файл найден, но OpenCV не смог распознать изображение: {image_path}. "
            "Проверь, что это действительно JPG/PNG и файл не повреждён."
        )

    height, width = image.shape[:2]
    if WIDTH > 0 and width > WIDTH:
        new_height = int(height * WIDTH / width)
        image = cv2.resize(
            image,
            (WIDTH, new_height),
            interpolation=cv2.INTER_AREA,
        )

    print(f"Изображение: {image_path}")
    print(f"Размер для обработки: {image.shape[1]} x {image.shape[0]}")
    return image


#ОТОБРАЖЕНИЕ РЕЗУЛЬТАТОВ 

def show(images, titles, cols=3, cmap="gray"):
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(5 * cols, 3.6 * rows),
        squeeze=False,
    )
    axes = axes.ravel()

    for axis, image, title in zip(axes, images, titles):
        axis.imshow(image, cmap=cmap)
        axis.set_title(title)
        axis.set_axis_off()

    for axis in axes[len(images):]:
        axis.set_axis_off()

    fig.tight_layout()
    plt.show()


def count_segments(labels):
    """Количество сегментов без фоновой метки 0."""
    return len(np.unique(labels[labels > 0]))


#ПОРОГОВАЯ СЕГМЕНТАЦИЯ

def threshold_segmentation(gray, rgb):
    # Global: единый порог для всего изображения.
    _, th_global = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    # Adaptive: локальный порог по среднему и гауссову взвешенному значениям.
    th_mean = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    th_gauss = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # Otsu's: автоматический подбор порога после размытия Гаусса.
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_threshold, th_otsu = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    show(
        [rgb, th_global, th_mean, th_gauss, th_otsu],
        [
            "Оригинал",
            "Global (T=127)",
            "Adaptive Mean",
            "Adaptive Gaussian",
            f"Otsu's (T={otsu_threshold:.0f})",
        ],
    )
    return blur


#НА ОСНОВЕ ГРАНИЦ: ОПЕРАТОР СОБЕЛЯ

def sobel_segmentation(blur):
    sobel_x = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    sobel_magnitude = cv2.magnitude(sobel_x, sobel_y)

    # Нормализация защищает от деления на ноль на однородном изображении.
    if sobel_magnitude.max() > 0:
        sobel = cv2.normalize(
            sobel_magnitude, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
    else:
        sobel = np.zeros_like(blur)

    _, sobel_binary = cv2.threshold(
        sobel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    show(
        [np.abs(sobel_x), np.abs(sobel_y), sobel, sobel_binary],
        [
            "Sobel X",
            "Sobel Y",
            "Sobel (модуль градиента)",
            "Границы (Otsu)",
        ],
        cols=2,
    )


#НА ОСНОВЕ КЛАСТЕРИЗАЦИИ

def clustering_segmentation(image, rgb):
    # K-Means: группировка пикселей по цвету с помощью cv2.kmeans().
    pixels = image.reshape((-1, 3)).astype(np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        10,
        1.0,
    )

    # Фиксируем начальное состояние генератора OpenCV для повторяемости результатов.
    cv2.setRNGSeed(42)
    kmeans_results = [rgb]
    kmeans_titles = ["Оригинал"]

    for clusters in (2, 4, 8):
        _, labels, centers = cv2.kmeans(
            pixels,
            clusters,
            None,
            criteria,
            10,
            cv2.KMEANS_RANDOM_CENTERS,
        )
        result = np.uint8(centers)[labels.flatten()].reshape(image.shape)
        kmeans_results.append(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        kmeans_titles.append(f"K-Means, K={clusters}")

    show(kmeans_results, kmeans_titles, cols=2)

    # MeanShift: сглаживание областей с близкими цветами и координатами.
    meanshift_results = [rgb]
    meanshift_titles = ["Оригинал"]

    for spatial_radius, color_radius in ((10, 20), (20, 40), (30, 60)):
        result = cv2.pyrMeanShiftFiltering(
            image,
            sp=spatial_radius,
            sr=color_radius,
        )
        meanshift_results.append(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        meanshift_titles.append(
            f"MeanShift sp={spatial_radius}, sr={color_radius}"
        )

    show(meanshift_results, meanshift_titles, cols=2)


#WATERSHED: ОБЩИЕ ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ

def erode(image, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.erode(image, kernel, iterations=iterations)


def dilate(image, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.dilate(image, kernel, iterations=iterations)


def remove_small_components(binary, min_area):
    """Удаляет белые связные компоненты, площадь которых меньше min_area."""
    binary = np.uint8(binary > 0) * 255
    number, component_labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    result = np.zeros_like(binary)

    for component_id in range(1, number):
        area = stats[component_id, cv2.CC_STAT_AREA]
        if area >= min_area:
            result[component_labels == component_id] = 255

    return result


def del_small_areas(thresh, area_black=100, area_white=100):
    """Удаляет мелкие белые области и заполняет мелкие чёрные области."""
    white_areas = remove_small_components(thresh, area_white)
    black_areas = remove_small_components(255 - white_areas, area_black)
    return 255 - black_areas


def find_peaks(distance, mask, min_distance):
    """Поиск локальных максимумов с минимальным расстоянием между маркерами.

    Реализует необходимую для первого примера Watershed стадию peak_local_max,
    не требуя установки scikit-image.
    """
    local_maximum = distance == ndi.maximum_filter(distance, size=3)
    peak_mask = local_maximum & mask & (distance > 0)

    # Объединяем соседние пиксели одной площадки максимума в одну точку.
    peak_labels, peak_count = ndi.label(peak_mask)
    candidates = []
    for peak_id in range(1, peak_count + 1):
        coordinates = np.argwhere(peak_labels == peak_id)
        values = distance[peak_labels == peak_id]
        best_index = int(np.argmax(values))
        y, x = coordinates[best_index]
        candidates.append((float(distance[y, x]), int(y), int(x)))

    candidates.sort(reverse=True)

    # Подавление близких максимумов: оставляем точки не ближе min_distance.
    selected = []
    min_distance_squared = max(1, min_distance) ** 2
    for _, y, x in candidates:
        is_far_enough = all(
            (y - selected_y) ** 2 + (x - selected_x) ** 2 >= min_distance_squared
            for selected_y, selected_x in selected
        )
        if is_far_enough:
            selected.append((y, x))

    # Гарантируем хотя бы один маркер для каждой связной белой области.
    object_labels, object_count = ndi.label(mask)
    for object_id in range(1, object_count + 1):
        object_pixels = object_labels == object_id
        has_marker = any(object_pixels[y, x] for y, x in selected)
        if not has_marker:
            y, x = ndi.maximum_position(distance, labels=object_labels, index=object_id)
            selected.append((int(y), int(x)))

    return selected


def watershed_1(gray, block=101, C=10, min_distance=50, area=100, return_stages=False):
    """Первый вариант Watershed по примеру 1 методички.

    Этапы: бинаризация -> морфологическая обработка -> distance transform
    -> локальные максимумы -> маркеры -> заполнение водосборных бассейнов.
    При return_stages=True дополнительно возвращает данные для наглядного графика.
    """
    if block % 2 == 0:
        raise ValueError("Параметр block для adaptiveThreshold должен быть нечётным.")

    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, C
    )
    binary = erode(dilate(binary))
    binary = del_small_areas(binary, area, area)
    mask = binary > 0

    # Преобразование расстояния: расстояние каждого пикселя объекта до фона.
    distance = ndi.distance_transform_edt(mask)
    peaks = find_peaks(distance, mask, min_distance)

    markers = np.zeros(gray.shape, dtype=np.int32)
    for marker_id, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = marker_id

    if not peaks:
        labels = np.zeros(gray.shape, dtype=np.int32)
    elif skimage_watershed is not None:
        labels = skimage_watershed(-distance, markers, mask=mask)
    else:
        # Запасной вариант на OpenCV, если scikit-image не установлен.
        normalized_distance = cv2.normalize(
            distance, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
        surface_bgr = cv2.cvtColor(255 - normalized_distance, cv2.COLOR_GRAY2BGR)
        cv_markers = np.ones(gray.shape, dtype=np.int32)
        cv_markers[mask] = 0
        for marker_id, (y, x) in enumerate(peaks, start=2):
            cv_markers[y, x] = marker_id
        cv_markers = cv2.watershed(surface_bgr, cv_markers)
        labels = cv_markers.copy()
        labels[~mask] = 0
        labels[labels <= 1] = 0

    if return_stages:
        return labels.astype(np.int32), binary, distance, markers
    return labels.astype(np.int32)


def watershed_boundaries(labels):
    """Возвращает пиксели-дамбы между соседними сегментами."""
    boundaries = np.zeros(labels.shape, dtype=bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        shifted = np.roll(labels, shift=(dy, dx), axis=(0, 1))
        valid = (labels > 0) & (shifted > 0) & (labels != shifted)
        boundaries |= valid
        boundaries |= np.roll(valid, shift=(-dy, -dx), axis=(0, 1))
    return boundaries



def _select_real_profile_and_dam(gray):
    """Выбирает сечение исходного серого изображения и реальный пик-седло.

    Яркость пикселей используется как высота рельефа. Ищем две соседние
    выраженные впадины (локальные минимумы) и максимум между ними. Этот
    максимум-седло является положением дамбы в одномерном профиле Watershed.
    Все координаты и высоты берутся из пикселей исходного изображения.
    """
    height, width = gray.shape
    if width < 30 or height < 1:
        raise ValueError("Для построения профиля Watershed изображение слишком мало.")

    # Проверяем много горизонтальных сечений, чтобы выбрать профиль с двумя
    # хорошо различимыми соседними бассейнами, а не задавать кривую вручную.
    y_start = int(height * 0.05)
    y_end = max(y_start + 1, int(height * 0.95))
    row_candidates = np.unique(
        np.linspace(y_start, min(y_end, height - 1), min(160, height), dtype=int)
    )

    best = None
    for row_y in row_candidates:
        raw = gray[row_y].astype(np.float64)
        smooth = ndi.gaussian_filter1d(raw, sigma=3.0)
        dynamic_range = float(np.ptp(smooth))
        if dynamic_range < 2.0:
            continue

        min_distance = max(8, width // 100)
        prominence = max(3.0, dynamic_range * 0.045)
        minima, _ = signal_find_peaks(
            -smooth,
            prominence=prominence,
            distance=min_distance,
        )

        # На менее контрастных изображениях ослабляем критерий, но не
        # придумываем точки: минимумы всё равно находятся в реальном профиле.
        if len(minima) < 2:
            minima, _ = signal_find_peaks(
                -smooth,
                prominence=max(1.5, dynamic_range * 0.02),
                distance=max(6, width // 140),
            )

        if len(minima) < 2:
            continue

        for first, second in zip(minima[:-1], minima[1:]):
            if second - first < max(12, width // 80):
                continue

            saddle = int(first + np.argmax(smooth[first:second + 1]))
            saddle_height = float(smooth[saddle])
            first_depth = saddle_height - float(smooth[first])
            second_depth = saddle_height - float(smooth[second])
            basin_contrast = min(first_depth, second_depth)
            if basin_contrast <= 1.0:
                continue

            # Предпочитаем пару бассейнов с отчётливым общим седлом.
            score = basin_contrast * np.sqrt(float(second - first))
            if best is None or score > best["score"]:
                best = {
                    "row": int(row_y),
                    "raw": raw,
                    "profile": smooth,
                    "minima": (int(first), int(second)),
                    "saddle": saddle,
                    "score": float(score),
                }

    if best is None:
        # Резервный вариант для изображения без выраженных локальных минимумов:
        # берём самые низкие точки в левой и правой половинах лучшего реального
        # сечения, а дамбу ставим в фактический максимум между ними.
        fallback_score = -np.inf
        fallback = None
        for row_y in row_candidates:
            raw = gray[row_y].astype(np.float64)
            smooth = ndi.gaussian_filter1d(raw, sigma=3.0)
            middle = width // 2
            first = int(np.argmin(smooth[:middle]))
            second = middle + int(np.argmin(smooth[middle:]))
            if second <= first + 2:
                continue
            saddle = int(first + np.argmax(smooth[first:second + 1]))
            depth = float(smooth[saddle] - max(smooth[first], smooth[second]))
            if depth > fallback_score:
                fallback_score = depth
                fallback = {
                    "row": int(row_y),
                    "raw": raw,
                    "profile": smooth,
                    "minima": (first, second),
                    "saddle": saddle,
                    "score": depth,
                }
        if fallback is None:
            raise ValueError("Не удалось построить профиль высот для Watershed.")
        best = fallback

    # Границы показываемого участка — соседние максимумы профиля вокруг пары
    # выбранных минимумов. Они также получены из фактических значений снимка.
    profile = best["profile"]
    dynamic_range = float(np.ptp(profile))
    maxima, _ = signal_find_peaks(
        profile,
        prominence=max(1.0, dynamic_range * 0.015),
        distance=max(6, width // 140),
    )
    first_minimum, second_minimum = best["minima"]
    left_candidates = maxima[maxima < first_minimum]
    right_candidates = maxima[maxima > second_minimum]
    left_border = int(left_candidates[-1]) if len(left_candidates) else 0
    right_border = int(right_candidates[0]) if len(right_candidates) else width - 1

    best["left_border"] = left_border
    best["right_border"] = right_border
    return best


def plot_watershed_flooding_model(gray):
    """Строит модель затопления именно по пикселям исходного изображения.

    Горизонтальное сечение серого изображения трактуется как профиль рельефа:
    X — координата пикселя, Z — его яркость. Два локальных минимума задают
    соседние водосборные бассейны, а максимальная точка между ними (седло)
    вычисляется непосредственно из профиля и отмечается как дамба.
    """
    data = _select_real_profile_and_dam(gray)
    profile = data["profile"]
    raw_profile = data["raw"]
    row_y = data["row"]
    first_minimum, second_minimum = data["minima"]
    dam_x = data["saddle"]
    left_border = data["left_border"]
    right_border = data["right_border"]

    x = np.arange(profile.size)
    z_min = float(profile.min())
    z_max = float(profile.max())
    z_span = max(1.0, z_max - z_min)
    first_min_z = float(profile[first_minimum])
    second_min_z = float(profile[second_minimum])
    dam_z = float(profile[dam_x])

    # Первый уровень заполняет обе впадины, но остаётся ниже седла.
    lower_basin_level = max(first_min_z, second_min_z)
    water_low = lower_basin_level + 0.38 * max(0.0, dam_z - lower_basin_level)
    # Второй уровень доходит до фактического седла — здесь бассейны встречаются.
    water_high = dam_z

    fig = plt.figure(figsize=(17, 8))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.0, 3.0), hspace=0.36)
    image_axis = fig.add_subplot(grid[0, :])
    image_axis.imshow(gray, cmap="gray", aspect="auto")
    image_axis.axhline(row_y, color="red", linewidth=1.8)
    image_axis.set_title(
        f"Исходное изображение: профиль взят из строки y = {row_y} пикселя",
        fontsize=11,
    )
    image_axis.set_xlabel("X — координата пикселя")
    image_axis.set_ylabel("Y")

    axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
    titles = [
        "1. Рельеф исходного изображения",
        "2. Начало затопления: отдельные бассейны",
        "3. Бассейны встретились: образуется дамба",
    ]

    for axis, title in zip(axes, titles):
        axis.plot(x, raw_profile, color="0.72", linewidth=0.7, alpha=0.75,
                  label="исходная яркость пикселей")
        axis.plot(x, profile, color="black", linewidth=1.7,
                  label="сглаженный профиль")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("X — координата пикселя")
        axis.set_ylabel("Z — яркость / высота (0–255)")
        axis.set_xlim(left_border, right_border)
        axis.set_ylim(max(-2, z_min - 0.08 * z_span), min(270, z_max + 0.18 * z_span))
        axis.grid(alpha=0.18)

    # Панель 1: отмечаем два реальных минимума и найденное между ними седло.
    axes[0].scatter(
        [first_minimum, second_minimum],
        [first_min_z, second_min_z],
        color="#1769aa", s=42, zorder=5, label="минимумы (начала бассейнов)",
    )
    axes[0].scatter(
        [dam_x], [dam_z], color="#d62728", s=55, zorder=6,
        label="седло — место дамбы",
    )
    axes[0].annotate(
        "седло / будущая дамба",
        xy=(dam_x, dam_z),
        xytext=(dam_x, min(z_max, dam_z + 0.22 * z_span)),
        ha="center", fontsize=8, color="#b21f2d",
        arrowprops=dict(arrowstyle="->", color="#b21f2d"),
    )
    axes[0].legend(fontsize=7, loc="best")

    # Панель 2: заполняем впадины водой ниже седловины — бассейны ещё разделены.
    axes[1].fill_between(
        x, profile, water_low,
        where=(profile <= water_low) & (x >= left_border) & (x <= dam_x),
        interpolate=True, color="#2878c8", alpha=0.72,
        label="вода в левом бассейне",
    )
    axes[1].fill_between(
        x, profile, water_low,
        where=(profile <= water_low) & (x >= dam_x) & (x <= right_border),
        interpolate=True, color="#2878c8", alpha=0.72,
        label="вода в правом бассейне",
    )
    axes[1].hlines(
        water_low, left_border, right_border, color="#125a9c", linewidth=1.3,
        linestyle="--", label="уровень воды",
    )
    axes[1].scatter(
        [first_minimum, second_minimum], [first_min_z, second_min_z],
        color="#1769aa", s=30, zorder=5,
    )
    axes[1].legend(fontsize=7, loc="best")

    # Панель 3: вода доходит ровно до найденного седла. В этой точке
    # соприкасающиеся бассейны разделяются дамбой — вертикальной линией.
    axes[2].fill_between(
        x, profile, water_high,
        where=(profile <= water_high) & (x >= left_border) & (x <= dam_x),
        interpolate=True, color="#2878c8", alpha=0.72,
        label="водосборные бассейны",
    )
    axes[2].fill_between(
        x, profile, water_high,
        where=(profile <= water_high) & (x >= dam_x) & (x <= right_border),
        interpolate=True, color="#2878c8", alpha=0.72,
    )
    axes[2].hlines(
        water_high, left_border, right_border, color="#125a9c", linewidth=1.3,
        linestyle="--", label="уровень воды у седла",
    )
    dam_top = min(255.0, max(dam_z + 0.32 * z_span, water_high + 0.08 * z_span))
    axes[2].vlines(
        dam_x, dam_z, dam_top, color="#d62728", linewidth=3.0, zorder=7,
        label="дамба — реальная граница бассейнов",
    )
    axes[2].scatter([dam_x], [dam_z], color="#d62728", s=38, zorder=8)
    axes[2].annotate(
        f"дамба\nx={dam_x}, Z={dam_z:.1f}",
        xy=(dam_x, dam_z + 0.12 * z_span),
        xytext=(dam_x + max(8, profile.size * 0.04), dam_top),
        fontsize=8, color="#b21f2d",
        arrowprops=dict(arrowstyle="->", color="#b21f2d"),
    )
    axes[2].legend(fontsize=7, loc="best")

    fig.suptitle(
        "Модель затопления Watershed по реальному профилю исходной фотографии",
        fontsize=14,
    )
    fig.text(
        0.5, 0.015,
        "Z — яркость пикселей исходного изображения; синим показана вода в понижениях; "
        "красная вертикаль поставлена в фактической точке максимума между двумя "
        "найденными минимумами профиля (седле), а не в заранее заданной координате.",
        ha="center", fontsize=9,
    )
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.10, top=0.90, hspace=0.38, wspace=0.34)
    plt.show()


def plot_watershed_explanation(gray, labels, binary, distance, markers):
    """Наглядный график бассейнов и дамб с этапами алгоритма из методички."""
    boundaries = watershed_boundaries(labels)
    basin_view = labels.astype(float).copy()
    basin_view[labels == 0] = np.nan

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()

    axes[0].imshow(binary, cmap="gray")
    axes[0].set_title("1. Бинарное изображение")

    distance_plot = axes[1].imshow(distance, cmap="terrain")
    axes[1].set_title("2. Карта расстояний (рельеф)")
    fig.colorbar(distance_plot, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(gray, cmap="gray")
    marker_y, marker_x = np.nonzero(markers)
    axes[2].scatter(marker_x, marker_y, s=9, c="red", marker="o")
    axes[2].set_title("3–4. Локальные максимумы и маркеры")

    axes[3].imshow(basin_view, cmap=plt.cm.nipy_spectral, interpolation="nearest")
    axes[3].set_title(f"Водосборные бассейны: {count_segments(labels)} сегм.")

    axes[4].imshow(boundaries, cmap="gray")
    axes[4].set_title("Дамбы — границы между сегментами")

    axes[5].imshow(cv2.cvtColor(draw_contours(gray, labels), cv2.COLOR_BGR2RGB))
    axes[5].imshow(boundaries, cmap="autumn", alpha=0.9)
    axes[5].set_title("Сегменты и дамбы на исходном изображении")

    for axis in axes:
        axis.set_axis_off()

    fig.suptitle(
        "Сегментация методом водораздела (Watershed)\n"
        "Каждый пиксель относится к бассейну или к границе (дамбе)",
        fontsize=14,
    )
    fig.tight_layout()
    plt.show()


def draw_contours(gray, labels):
    result = cv2.cvtColor(gray.copy(), cv2.COLOR_GRAY2BGR)

    for segment_id in np.unique(labels):
        if segment_id <= 0:
            continue

        segment_mask = np.uint8(labels == segment_id) * 255
        contours, _ = cv2.findContours(
            segment_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

    return result


def run_watershed_1(gray):
    print("\nПервый вариант Watershed: физическая модель затопления рельефа по исходному изображению")
    plot_watershed_flooding_model(gray)

    print("Первый вариант Watershed: сравнение параметров")
    results = []
    titles = []

    for block, C, min_distance, area in PARAMS_WATERSHED_1:
        labels = watershed_1(gray, block, C, min_distance, area)
        contours = draw_contours(gray, labels)
        segment_count = count_segments(labels)

        results.extend([
            labels,
            cv2.cvtColor(contours, cv2.COLOR_BGR2RGB),
        ])
        titles.extend([
            f"block={block}, C={C}, min_dist={min_distance}, area={area}\n"
            f"Сегментов: {segment_count}",
            "Найденные границы",
        ])
        print(
            f"block={block}, C={C}, min_distance={min_distance}, area={area}: "
            f"сегментов = {segment_count}"
        )

    show(results, titles, cols=4, cmap=plt.cm.nipy_spectral)

    # Итоговый результат с выбранным набором параметров.
    block, C, min_distance, area = BEST_WATERSHED_1
    labels, binary, distance, markers = watershed_1(
        gray, block, C, min_distance, area, return_stages=True
    )
    contours = draw_contours(gray, labels)
    print(
        "Выбранные параметры первого Watershed:", BEST_WATERSHED_1,
        "| сегментов:", count_segments(labels)
    )

    show(
        [gray, labels, cv2.cvtColor(contours, cv2.COLOR_BGR2RGB)],
        [
            "Оригинальное изображение",
            "Сегментация водораздела",
            "Найденные границы",
        ],
        cols=3,
        cmap=plt.cm.nipy_spectral,
    )

    # Отдельный подробный график: бинарная маска, карта расстояний,
    # маркеры, водосборные бассейны и дамбы — как требуется в методичке.
    plot_watershed_explanation(gray, labels, binary, distance, markers)


#WATERSHED: ВТОРОЙ ВАРИАНТ

def watershed_2(image, k=0.7, open_it=2, bg_it=3):
    """Второй вариант Watershed по примеру 2 методички OpenCV."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1. Бинарное изображение методом Otsu с инверсией.
    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    # 2. Удаление шума морфологическим открытием.
    kernel = np.ones((3, 3), dtype=np.uint8)
    opening = cv2.morphologyEx(
        thresh,
        cv2.MORPH_OPEN,
        kernel,
        iterations=open_it,
    )

    # 3. Область фона.
    sure_bg = cv2.dilate(opening, kernel, iterations=bg_it)

    # 4. Преобразование расстояния и выделение переднего плана.
    distance_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(
        distance_transform,
        k * distance_transform.max(),
        255,
        0,
    )
    sure_fg = np.uint8(sure_fg)

    # 5. Неизвестная область и маркировка связных компонентов.
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers.astype(np.int32) + 1
    markers[unknown == 255] = 0

    # 6. Водораздел OpenCV.
    markers = cv2.watershed(image.copy(), markers)

    # В методичке границы помечаются белым цветом и накладываются на оригинал.
    colored_markers = np.zeros_like(image)
    colored_markers[markers == -1] = (255, 255, 255)
    segmented_image = cv2.addWeighted(
        image, 0.2,
        colored_markers, 0.8,
        0,
    )

    segment_count = len(np.unique(markers[markers > 1]))
    return segmented_image, sure_fg, segment_count


def run_watershed_2(image):
    print("\nВторой вариант Watershed: сравнение параметров")
    results = []
    titles = []

    for k, open_it, bg_it in PARAMS_WATERSHED_2:
        segmented, sure_fg, segment_count = watershed_2(
            image, k, open_it, bg_it
        )
        results.extend([
            sure_fg,
            cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB),
        ])
        titles.extend([
            f"sure_fg: k={k}, opening={open_it}",
            f"Результат, сегментов: {segment_count}",
        ])
        print(
            f"k={k}, opening={open_it}, bg={bg_it}: "
            f"сегментов = {segment_count}"
        )

    show(results, titles, cols=4)

    # Итоговый результат с выбранным набором параметров.
    k, open_it, bg_it = BEST_WATERSHED_2
    segmented, _, segment_count = watershed_2(image, k, open_it, bg_it)
    print(
        "Выбранные параметры второго Watershed:", BEST_WATERSHED_2,
        "| сегментов:", segment_count
    )
    show(
        [cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
         cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB)],
        ["Оригинальное изображение", "Итоговый Watershed (вариант 2)"],
        cols=2,
    )


# маин

def main():
    image = load_image()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    print("\n1. Пороговая сегментация")
    blur = threshold_segmentation(gray, rgb)

    print("\n2. Сегментация на основе границ: оператор Собеля")
    sobel_segmentation(blur)

    print("\n3. Сегментация на основе кластеризации: K-Means и MeanShift")
    clustering_segmentation(image, rgb)

    print("\n4. Сегментация на основе регионов: Watershed, пример 1")
    run_watershed_1(gray)

    print("\n5. Сегментация на основе регионов: Watershed, пример 2")
    run_watershed_2(image)

    print("\nОбработка завершена.")


if __name__ == "__main__":
    main()
