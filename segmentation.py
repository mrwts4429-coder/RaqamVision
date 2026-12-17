import os

import cv2
import numpy as np

# أقصى عدد أرقام منطقي في صورة واحدة. لو التقطيع طلّع أكتر من كده يبقى
# شوشرة/ورق منقّط مش أرقام، فبنرجّع نتيجة فاضية بدل مئات الأصفار.
MAX_DIGITS = 40


def segment_digits(img, debug_dir=None, return_info=False):
    """
    بتاخد صورة BGR وترجع:
    1. output_img: الصورة وعليها المربعات الخضراء المترقمة
    2. digits_28: قائمة صور الأرقام مقاس 28x28 (لموديل Custom CNN)
    3. digits_224: قائمة صور الأرقام مقاس 224x224 (لموديلات Transfer Learning)

    التقطيع متعمد يفصل رقمين متجاورين، ويجمع أجزاء الرقم الواحد
    (زي شرطات ٧ و٨) لو الصندوق الناتج لسه بحجم رقم واحد.

    debug_dir: لو اتحدد فولدر، بيحفظ فيه صورة الـ binary عشان تشوفي
    الرقم طالع بكام قطعة فعلًا.
    """
    if img is None or img.size == 0:
        blank = np.zeros((1, 1, 3), dtype=np.uint8)
        return (blank, [], [], []) if return_info else (blank, [], [])

    img = _resize(img)
    # [جديد] الشوشرة بتتشال الأول، قبل ما التطبيع يكبّر الإضاءة الضعيفة
    # (لو كبّرنا الصورة وهي مليانة grain، الشوشرة هتتكبّر معاها).
    gray = _denoise(_ink_gray(img))
    page = _page_mask(gray)
    normalized, flattened = _normalize(gray, page)
    binary = _best_binary(normalized, flattened, page)

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(debug_dir, "debug_normalized.png"), normalized)
        cv2.imwrite(os.path.join(debug_dir, "debug_binary.png"), binary)

    # فحص الحبر الحقيقي على الصورة المسطّحة (قبل CLAHE) والمتطبّعة معاً
    # عشان الكلام الشفاف من ضهر الورقة ما يتكبرش ويتحسب أرقام.
    boxes = _components(binary, normalized, flattened, page)
    if len(boxes) > 80:
        # [جديد] عدد قطع مبالغ فيه = شوشرة أو ورق منقّط، فبنعيد بفلتر أشد.
        boxes = _components(binary, normalized, flattened, page, min_contrast=30.0, min_flat_contrast=24.0, min_area=60)
    boxes = _repair_boxes(boxes, binary)
    if len(boxes) > MAX_DIGITS:
        boxes = []

    output_img = img.copy()
    for idx, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(output_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(
            output_img, str(idx + 1), (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2
        )

    digits_28 = []
    digits_224 = []
    dot_flags = []
    ref_h = _line_height(boxes) if boxes else 8.0
    for (x, y, w, h) in boxes:
        canvas = _centered_canvas(binary[y:y + h, x:x + w])
        if canvas is None:
            continue
        digits_28.append(canvas)
        digits_224.append(cv2.resize(canvas, (224, 224), interpolation=cv2.INTER_AREA))
        # [جديد] الصفر العربي نقطة صغيرة. بعد التكبير لـ 20 بكسل الحجم الأصلي
        # بيضيع، فبنسجّل هنا هل الصندوق كان نقطة، والتطبيق يستخدم المعلومة دي.
        # شروط أشد: صغيرة فعلًا (≤45% من ارتفاع السطر) ومليانة حبر (≥50%)،
        # عشان ٥ (حلقة فاضية من جوه) ما تتحسبش نقطة.
        fill = float((binary[y:y + h, x:x + w] > 0).mean())
        dot_flags.append(
            bool(
                _is_dot((x, y, w, h), ref_h)
                and h <= 0.45 * ref_h and w <= 0.45 * ref_h
                and fill >= 0.50
            )
        )

    if return_info:
        return output_img, digits_28, digits_224, dot_flags
    return output_img, digits_28, digits_224


# ----------------------------------------------------------------------
# تحضير الصورة
# ----------------------------------------------------------------------
def _resize(img):
    height, width = img.shape[:2]
    long_side = max(height, width)
    if long_side < 800:
        # [جديد] صور واتساب/الكاميرا الصغيرة: كل حدود الحجم في الكود (مساحة 18،
        # ارتفاع 6...) معمولة لصور حوالي 1000 بكسل، فالنقطة الصغيرة (الصفر)
        # كانت بتقع تحت الحد. بنكبّر الصورة الأول.
        scale = 800.0 / float(long_side)
        return cv2.resize(
            img, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_CUBIC
        )
    if long_side <= 1400:
        return img
    scale = 1400.0 / float(long_side)
    return cv2.resize(
        img, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
    )


def _ink_gray(img):
    # أغمق قناة بتظهر الحبر الأسود والحبر الملون (الأزرق بيغمّق الأحمر).
    blue, green, red = cv2.split(img)
    return cv2.min(cv2.min(blue, green), red)


def _page_mask(gray):
    """أكبر منطقة فاتحة في الصورة (الورقة)، عشان السجادة/الخلفية الغامقة تتشال."""
    smooth = cv2.GaussianBlur(gray, (0, 0), 17)
    threshold = max(28.0, float(np.median(smooth)) * 0.42)
    page = (smooth > threshold).astype(np.uint8)
    page = cv2.morphologyEx(page, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    page = cv2.morphologyEx(page, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(page)
    if count <= 1:
        return np.ones(gray.shape, dtype=bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def _denoise(gray):
    """تنعيم الشوشرة (grain) مع الحفاظ على حواف الخط."""
    # h=3 (كانت 6): التنظيف القوي كان ممكن يمسح النقطة الصغيرة (الصفر).
    return cv2.fastNlMeansDenoising(gray, None, 3, 5, 15)


def _normalize(gray, page):
    """
    توحيد الإضاءة وإزالة الظلال:
    1. بنقدّر لون الورقة (مع الظل) بإغلاق مورفولوجي بنواة كبيرة تتناسب مع أكبر بُعد
       عشان لو المستخدم قصّ شريط رفيع (زوم عالي) النواة ما تمسحش الأرقام الكبيرة.
    2. القسمة على الخلفية بتخلي الورقة بيضا في كل مكان (flattened).
    3. CLAHE بيزوّد تباين الخط، والـ bilateral بينعّم من غير ما يمسح الحواف.
    """
    work = gray.copy()
    work[~page] = 255
    height, width = work.shape
    k = max(51, int(max(height, width) * 0.08) | 1)
    if k % 2 == 0:
        k += 1
    paper = cv2.morphologyEx(
        work, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    paper = cv2.GaussianBlur(paper, (0, 0), 21)
    paper = np.maximum(paper, 1)
    flattened = cv2.divide(work, paper, scale=255)
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(flattened)
    normalized = cv2.bilateralFilter(equalized, 5, 35, 35)
    return normalized, flattened


def _best_binary(normalized, flattened, page):
    height, width = normalized.shape
    # نستخدم max(h, w) عشان لو الصورة مقصوصة كشريط أفقي، النافذة تفضل أكبر من سُمك الرقم.
    block = max(45, int(max(height, width) * 0.06) | 1)
    if block % 2 == 0:
        block += 1
    candidates = []
    for offset in (7, 11, 15):
        mask = cv2.adaptiveThreshold(
            normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block, offset
        )
        mask[~page] = 0
        candidates.append(mask)

    flat_blur = cv2.GaussianBlur(flattened, (3, 3), 0)
    page_vals = flat_blur[page]
    if page_vals.size > 0:
        otsu_t, _ = cv2.threshold(page_vals, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        otsu_mask = np.where((flat_blur < otsu_t) & page, np.uint8(255), np.uint8(0))
        candidates.append(otsu_mask)

    kernel = max(29, int(max(height, width) * 0.04) | 1)
    if kernel % 2 == 0:
        kernel += 1
    blackhat = cv2.morphologyEx(
        normalized, cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    )
    _, hat_mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hat_mask[~page] = 0
    candidates.append(hat_mask)

    best_mask = candidates[0]
    best_score = None
    for mask in candidates:
        # إغلاق صغير يلمّ شروخ القلم الرفيعة من غير ما يلزق رقمين جنب بعض.
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        score = _mask_score(closed)
        if best_score is None or score > best_score:
            best_score = score
            best_mask = closed
    return best_mask


def _mask_score(mask):
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    heights = []
    for index in range(1, count):
        width = stats[index, cv2.CC_STAT_WIDTH]
        height = stats[index, cv2.CC_STAT_HEIGHT]
        area = stats[index, cv2.CC_STAT_AREA]
        if area >= 18 and height >= 6 and width >= 3 and width < mask.shape[1] * 0.9:
            heights.append(height)
    if not heights:
        return -1e9
    heights = np.asarray(heights, dtype=np.float32)
    typical = float(np.percentile(heights, 75))
    if typical < 8:
        return -1e9
    inliers = np.sum((heights >= 0.40 * typical) & (heights <= 1.85 * typical))
    specks = np.sum(heights < 0.28 * typical)
    # عدد الأرقام مش ثابت، فالمعيار هو ثبات الارتفاع مش القرب من 10.
    return float(inliers) - 0.35 * float(specks)


# ----------------------------------------------------------------------
# استخراج المكونات المتصلة
# ----------------------------------------------------------------------
def _components(binary, gray, flattened, page, min_contrast=20.0, min_flat_contrast=18.0, min_area=18):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    boxes = []
    image_h, image_w = binary.shape
    # [جديد] حافة الورقة والظلال عند أطراف الصورة بتطلع صناديق شوشرة،
    # فبنستبعد أي حاجة قريبة من حافة الورقة أو لامسة لحافة الصورة.
    margin = max(5, int(min(image_h, image_w) * 0.03))
    inner = cv2.erode(page.astype(np.uint8), np.ones((margin, margin), np.uint8)) > 0
    # الـ erode مش بيقصّ من حافة الصورة نفسها، فبنقصّها بإيدينا.
    inner[:margin, :] = False
    inner[-margin:, :] = False
    inner[:, :margin] = False
    inner[:, -margin:] = False
    for index in range(1, count):
        x = int(stats[index, cv2.CC_STAT_LEFT])
        y = int(stats[index, cv2.CC_STAT_TOP])
        width = int(stats[index, cv2.CC_STAT_WIDTH])
        height = int(stats[index, cv2.CC_STAT_HEIGHT])
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < min_area or height < 6 or width < 3:
            continue
        if width > image_w * 0.92 or height > image_h * 0.92:
            continue
        if width / float(height) > 10:
            continue
        center_y = min(image_h - 1, y + height // 2)
        center_x = min(image_w - 1, x + width // 2)
        if not inner[center_y, center_x]:
            continue
        if x <= 1 or y <= 1 or x + width >= image_w - 1 or y + height >= image_h - 1:
            continue
        if not _strong_ink(labels, index, (x, y, width, height), gray, flattened, min_contrast, min_flat_contrast):
            continue
        boxes.append((x, y, width, height, area))
    return boxes


def _strong_ink(labels, index, box, gray, flattened, min_contrast=20.0, min_flat_contrast=18.0):
    """
    الحبر الحقيقي أغمق من الورق حواليه على الصورتين (المسطّحة قبل CLAHE والمتطبّعة).
    الطباعة الباهتة من ضهر الورقة والشوشرة بتكون أضعف بكتير قبل CLAHE.
    """
    x, y, w, h = box
    image_h, image_w = gray.shape
    pad = 6
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(image_w, x + w + pad), min(image_h, y + h + pad)

    component = labels[y0:y1, x0:x1] == index
    roi_gray = gray[y0:y1, x0:x1]
    roi_flat = flattened[y0:y1, x0:x1]
    dilated = cv2.dilate(component.astype(np.uint8), np.ones((9, 9), np.uint8))
    ring = (dilated > 0) & ~component
    if int(ring.sum()) < 8 or int(component.sum()) < 8:
        return False
    contrast = float(np.median(roi_gray[ring])) - float(np.median(roi_gray[component]))
    flat_contrast = float(np.median(roi_flat[ring])) - float(np.median(roi_flat[component]))
    return contrast >= min_contrast and flat_contrast >= min_flat_contrast


# ----------------------------------------------------------------------
# إصلاح الصناديق: دمج / فصل / امتصاص الفتات
# ----------------------------------------------------------------------
def _repair_boxes(boxes, binary):
    if not boxes:
        return []
    lines = _group_lines(boxes)
    processed = []
    for line in lines:
        line = _merge_line(line)
        line = _split_wide(line, binary)
        line = _merge_line(line)
        line = _absorb_inner_specks(line)
        line = _drop_leftover_specks(line)
        line = _drop_non_digits(line)
        if line:
            processed.append(sorted(line, key=lambda box: box[0]))
    processed = _drop_inconsistent_lines(processed)
    repaired = [box for line in processed for box in line]
    return [(box[0], box[1], box[2], box[3]) for box in repaired]


def _drop_inconsistent_lines(lines):
    """
    [معدّل] السطر الأساسي = السطر اللي فيه أكتر حبر (مش أكتر عدد صناديق).
    الأرقام الحقيقية فيها حبر كتير، والشوشرة قطع صغيرة كتير بس حبرها قليل.
    بعد كده:
    1. أي سطر ارتفاعه بعيد عن السطر الأساسي (أقل من 50% أو أكتر من 200%) بيتشال.
    2. أي صندوق صغير جدًا ومعزول عن باقي الأرقام (أبعد من ارتفاع سطر كامل)
       بيتشال. الصفر الحقيقي (نقطة) بيبقى قريب من أرقامه فمش بيتأثر.
    """
    if not lines:
        return lines

    def area_of(box):
        return box[4] if len(box) > 4 else box[2] * box[3]

    def ink(line):
        return sum(area_of(box) for box in line)

    main = max(lines, key=ink)
    main_h = _line_height(main)
    kept = [
        line for line in lines
        if 0.5 * main_h <= _line_height(line) <= 2.0 * main_h
    ]
    if not kept:
        kept = [main]

    result = []
    for line in kept:
        line_h = _line_height(line)
        typical = float(np.percentile([area_of(box) for box in line], 75))
        cleaned = []
        for i, box in enumerate(line):
            others = [other for j, other in enumerate(line) if j != i]
            small = area_of(box) < 0.30 * typical
            if small and others:
                nearest = min(_gap_x(box, other) for other in others)
                if nearest > 1.0 * line_h:
                    continue
            cleaned.append(box)
        if cleaned:
            result.append(cleaned)
    return result


def _group_lines(boxes):
    ordered = sorted(boxes, key=lambda box: box[1] + box[3] * 0.5)
    lines = []
    for box in ordered:
        center = box[1] + box[3] * 0.5
        placed = False
        for line in lines:
            centers = [item[1] + item[3] * 0.5 for item in line]
            height = float(np.median([item[3] for item in line]))
            if abs(center - float(np.median(centers))) <= 0.70 * max(height, box[3]):
                line.append(box)
                placed = True
                break
        if not placed:
            lines.append([box])

    # دمج السطر المائل: لو سطرين مش متداخلين أفقياً ونهاياتهم القريبة ماشية
    # بتدرّج رأسي بسيط (ورقة مايلة في الكاميرا)، يبقوا سطر واحد متصل.
    merged = True
    while merged and len(lines) > 1:
        merged = False
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                if _can_merge_tilted_lines(lines[i], lines[j]):
                    lines[i] = lines[i] + lines[j]
                    lines.pop(j)
                    merged = True
                    break
            if merged:
                break

    lines.sort(key=lambda line: float(np.median([box[1] for box in line])))
    return lines


def _can_merge_tilted_lines(line_a, line_b):
    ax0 = min(b[0] for b in line_a)
    ax1 = max(b[0] + b[2] for b in line_a)
    bx0 = min(b[0] for b in line_b)
    bx1 = max(b[0] + b[2] for b in line_b)
    # سطرين فوق بعض يتداخلوا أفقياً؛ السطر المائل الواحد مقاطعه مش متداخلة.
    if min(ax1, bx1) - max(ax0, bx0) > 0:
        return False
    ref_h = _line_height(line_a + line_b)
    best_pair = min(
        ((_gap_x(a, b), a, b) for a in line_a for b in line_b),
        key=lambda item: item[0],
    )
    gap_x, box_a, box_b = best_pair
    if gap_x > 3.5 * ref_h:
        return False
    cy_a = box_a[1] + box_a[3] * 0.5
    cy_b = box_b[1] + box_b[3] * 0.5
    return abs(cy_a - cy_b) <= 0.85 * max(ref_h, box_a[3], box_b[3])


def _line_height(boxes):
    heights = np.asarray([box[3] for box in boxes], dtype=np.float32)
    return max(8.0, float(np.percentile(heights, 75)))


def _merge_line(boxes):
    boxes = list(boxes)
    if len(boxes) <= 1:
        return boxes
    changed = True
    while changed and len(boxes) > 1:
        changed = False
        boxes = sorted(boxes, key=lambda box: box[0])
        height = _line_height(boxes)
        best = None
        for i in range(len(boxes)):
            ix = boxes[i][0] + boxes[i][2]
            for j in range(i + 1, len(boxes)):
                if boxes[j][0] > ix + 0.50 * height:
                    break
                if _can_merge(boxes[i], boxes[j], height):
                    gap = _gap_x(boxes[i], boxes[j])
                    overlap = _overlap_x(boxes[i], boxes[j])
                    rank = gap - overlap
                    if best is None or rank < best[0]:
                        best = (rank, i, j)
        if best is not None:
            _, i, j = best
            merged = _union(boxes[i], boxes[j])
            boxes = [box for index, box in enumerate(boxes) if index != i and index != j]
            boxes.append(merged)
            changed = True
    return boxes


def _can_merge(a, b, height):
    union = _union(a, b)
    union_w = float(union[2])
    union_h = float(union[3])
    if union_h < 0.35 * height:
        return False
    # رقم عربي واحد مش أعرض من ارتفاعه بشكل واضح. رقمين جنب بعض أعرض.
    if union_w > 1.20 * union_h and union_w > 0.95 * height:
        return False
    if union_h > 1.70 * height:
        return False

    gap_x = _gap_x(a, b)
    overlap_x = _overlap_x(a, b)
    overlap_y = _overlap_y(a, b)
    if overlap_y <= 0 and _gap_y(a, b) > 0.22 * height:
        return False
    if overlap_x <= 0 and gap_x > 0.34 * height:
        return False

    if _is_dot(a, height) or _is_dot(b, height):
        # الصفر نقطة صغيرة. ما تتلصقش بجارها إلا لو واقعة جوه جسمه.
        buried = overlap_x >= 0.55 * min(a[2], b[2]) and overlap_y >= 0.45 * min(a[3], b[3])
        return buried

    # [جديد] شكل ٨ (Λ): خطين مايلين طويلين بيتلامسوا تقريبًا عند القمة،
    # والصندوق الناتج لسه أطول من عرضه أو مربع. شرط العرض الأدنى بيمنع
    # دمج رقمين ١ جنب بعض (الـ ١ رفيعة جدًا).
    tall_a = a[3] >= 0.55 * height
    tall_b = b[3] >= 0.55 * height
    leaning_a = a[2] >= 0.18 * height
    leaning_b = b[2] >= 0.18 * height
    if (tall_a and tall_b and leaning_a and leaning_b
            and gap_x <= 0.08 * height
            and overlap_y >= 0.60 * min(a[3], b[3])
            and union_w <= 1.00 * union_h):
        return True

    thin_a = _is_thin_stroke(a, height)
    thin_b = _is_thin_stroke(b, height)
    if thin_a and thin_b:
        # شرطات ٧ و٨: رفيعين، قريبين جدًا، والصندوق الناتج لسه أطول من عرضه.
        if union_w > 1.08 * union_h:
            return False
        # [معدّل] كانت 0.20، قلّلناها عشان رقمين رفيعين جنب بعض ما يتدمجوش.
        if overlap_x <= 0 and gap_x > 0.12 * height:
            return False
        return True

    full_a = _is_full_digit(a, height)
    full_b = _is_full_digit(b, height)
    if full_a and full_b and overlap_x < 0.20 * min(a[2], b[2]):
        return False

    fragment = (not full_a) or (not full_b)
    # [معدّل] كانت gap <= 0.24*height و union_w <= 1.05*height، وده كان
    # بيدمج أي رقم مش "كامل" (زي ١) مع جاره. دلوقتي لازم تلامس تقريبًا أو تداخل واضح.
    close = gap_x <= 0.08 * height or overlap_x > 0.25 * min(a[2], b[2])
    if fragment and close and union_w <= 1.00 * union_h:
        return True
    if overlap_x > 0.30 * min(a[2], b[2]) and overlap_y > 0.20 * min(a[3], b[3]):
        return union_w <= 1.25 * union_h
    return False


def _is_thin_stroke(box, height):
    width, box_h = box[2], box[3]
    return box_h >= 0.58 * height and width <= 0.50 * box_h and width <= 0.55 * height


def _is_full_digit(box, height):
    width, box_h = box[2], box[3]
    if box_h < 0.72 * height:
        return False
    if _is_dot(box, height) or _is_thin_stroke(box, height):
        return False
    return width >= 0.34 * box_h


def _is_dot(box, height):
    """صفر عربي مكتوب نقطة/دايرة صغيرة، مش فتات القلم."""
    width, box_h = float(box[2]), float(box[3])
    if box_h < 0.16 * height or width < 0.16 * height:
        return False
    if box_h > 0.70 * height or width > 0.70 * height:
        return False
    aspect = width / max(1.0, box_h)
    if not (0.55 <= aspect <= 1.75):
        return False
    area = float(box[4]) if len(box) > 4 else width * box_h
    return area >= 0.45 * width * box_h


def _split_wide(boxes, binary):
    height = _line_height(boxes) if boxes else 8.0
    pieces = []
    for box in boxes:
        pieces.extend(_split_box(box, binary, height))
    return pieces


def _split_box(box, binary, height):
    x, y, width, box_h = [int(v) for v in box[:4]]
    if width < max(1.55 * box_h, 1.35 * height):
        return [box]
    crop = binary[y:y + box_h, x:x + width]
    if crop.size == 0:
        return [box]
    columns = (crop > 0).sum(axis=0).astype(np.float32)
    if columns.max() <= 0:
        return [box]
    kernel = max(3, int(box_h * 0.06) | 1)
    smoothed = np.convolve(columns, np.ones(kernel, dtype=np.float32) / kernel, mode="same")
    left = int(width * 0.22)
    right = int(width * 0.78)
    if right <= left + 1:
        return [box]
    valley = left + int(np.argmin(smoothed[left:right]))
    if smoothed[valley] > 0.10 * float(smoothed.max()):
        return [box]
    if smoothed[:valley].max() < 0.22 * smoothed.max() or smoothed[valley + 1:].max() < 0.22 * smoothed.max():
        return [box]
    parts = []
    for piece in (
        _tighten((x, y, valley, box_h, 0), binary),
        _tighten((x + valley, y, width - valley, box_h, 0), binary),
    ):
        if piece is None:
            continue
        parts.extend(_split_box(piece, binary, height))
    return parts or [box]


def _tighten(box, binary):
    x, y, width, height = [int(v) for v in box[:4]]
    image_h, image_w = binary.shape
    x = max(0, x)
    y = max(0, y)
    width = min(width, image_w - x)
    height = min(height, image_h - y)
    if width < 3 or height < 6:
        return None
    crop = binary[y:y + height, x:x + width]
    ys, xs = np.where(crop > 0)
    if len(xs) == 0:
        return None
    nx = x + int(xs.min())
    ny = y + int(ys.min())
    nw = int(xs.max() - xs.min() + 1)
    nh = int(ys.max() - ys.min() + 1)
    area = int((crop > 0).sum())
    return (nx, ny, nw, nh, area)


def _absorb_inner_specks(boxes):
    """فتات القلم اللي واقعة جوه رقم متقطع (قمة الـ ٨ مثلًا) تتضمّ لصاحبها."""
    if len(boxes) <= 1:
        return boxes
    height = _line_height(boxes)
    boxes = sorted(boxes, key=lambda box: box[4] if len(box) > 4 else box[2] * box[3], reverse=True)
    consumed = set()
    for i in range(len(boxes)):
        if i in consumed or _is_dot(boxes[i], height):
            continue
        for j in range(len(boxes)):
            if i == j or j in consumed:
                continue
            speck = boxes[j]
            if _is_dot(speck, height):
                # [جديد] الصفر الحقيقي بيبقى جنب الرقم مش جواه. فالنقطة بتتضم
                # بس لو مركزها فعلًا جوه صندوق رقم طويل (زي نقطة قمة الـ ٨).
                if boxes[i][3] >= 0.60 * height and _center_inside(speck, boxes[i], 0):
                    boxes[i] = _union(boxes[i], speck)
                    consumed.add(j)
                continue
            if speck[3] > 0.42 * height and speck[2] > 0.42 * height:
                continue
            pad = max(2.0, 0.08 * height)
            if _center_inside(speck, boxes[i], pad):
                boxes[i] = _union(boxes[i], speck)
                consumed.add(j)
    return [box for index, box in enumerate(boxes) if index not in consumed]


def _drop_leftover_specks(boxes):
    if not boxes:
        return boxes
    height = _line_height(boxes)
    areas = np.asarray([
        box[4] if len(box) > 4 else box[2] * box[3] for box in boxes
    ], dtype=np.float32)
    typical_area = float(np.percentile(areas, 60))
    kept = []
    for box, area in zip(boxes, areas):
        if _is_dot(box, height):
            kept.append(box)
            continue
        if box[3] >= 0.42 * height or area >= 0.22 * typical_area:
            kept.append(box)
    return kept or boxes


# ----------------------------------------------------------------------
# دوال هندسية مساعدة
# ----------------------------------------------------------------------
def _drop_non_digits(boxes):
    """
    [جديد] شوشرة مش أرقام:
    - خطوط أفقية (حواف/ظلال): العرض أكبر من 2.2× الارتفاع. الرقم العربي
      مش بالعرض ده (والـ ١ رفيعة طولية فمش بتتأثر).
    - بقع مصمتة كبيرة (ظل): الحبر مالي أكتر من 80% من الصندوق.
    النقطة الصغيرة (الصفر) بتفضل زي ما هي.
    """
    if not boxes:
        return boxes
    height = _line_height(boxes)
    kept = []
    for box in boxes:
        width, box_h = box[2], box[3]
        area = box[4] if len(box) > 4 else width * box_h
        if _is_dot(box, height):
            kept.append(box)
            continue
        if width > 2.2 * box_h:
            continue
        fill = area / float(max(1, width * box_h))
        # خط اليد رفيع (الحبر عادة 25-50% من الصندوق). فوق 65% يبقى بقعة/ظل.
        if fill > 0.65 and width >= 0.45 * box_h and box_h >= 0.50 * height:
            continue
        kept.append(box)
    # لو كل الصناديق طلعت شوشرة بنرجّع قائمة فاضية (مش بنرجّع الشوشرة).
    return kept


def _center_inside(inner, outer, pad):
    cx = inner[0] + inner[2] * 0.5
    cy = inner[1] + inner[3] * 0.5
    return (
        outer[0] - pad <= cx <= outer[0] + outer[2] + pad
        and outer[1] - pad <= cy <= outer[1] + outer[3] + pad
    )


def _union(a, b):
    x1 = min(a[0], b[0])
    y1 = min(a[1], b[1])
    x2 = max(a[0] + a[2], b[0] + b[2])
    y2 = max(a[1] + a[3], b[1] + b[3])
    area = (a[4] if len(a) > 4 else 0) + (b[4] if len(b) > 4 else 0)
    return (int(x1), int(y1), int(x2 - x1), int(y2 - y1), int(area))


def _gap_x(a, b):
    return float(max(0, max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2])))


def _gap_y(a, b):
    return float(max(0, max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3])))


def _overlap_x(a, b):
    return float(max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])))


def _overlap_y(a, b):
    return float(max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])))


# ----------------------------------------------------------------------
# تجهيز الرقم للموديل
# ----------------------------------------------------------------------
def _centered_canvas(crop):
    if crop.size == 0:
        return None
    ys, xs = np.where(crop > 0)
    if len(xs) == 0:
        return None
    tight = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    max_dim = max(tight.shape)
    scale = 20.0 / float(max_dim)
    new_w = max(2, int(round(tight.shape[1] * scale)))
    new_h = max(2, int(round(tight.shape[0] * scale)))
    resized = cv2.resize(tight, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    ox = (28 - new_w) // 2
    oy = (28 - new_h) // 2
    canvas[oy:oy + new_h, ox:ox + new_w] = resized
    return canvas


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    sample = cv2.imread("test.jpg")
    if sample is None:
        sample = cv2.imread("test_sheet.jpg")
    output_img, digits_28, digits_224 = segment_digits(sample, debug_dir="debug")

    if len(digits_28) == 0:
        print("لم يتم اكتشاف أي أرقام في الصورة!")
    else:
        fig, axes = plt.subplots(1, len(digits_28), figsize=(12, 3))
        if len(digits_28) == 1:
            axes = [axes]
        for idx, digit_img in enumerate(digits_28):
            axes[idx].imshow(digit_img, cmap="gray")
            axes[idx].set_title(f"#{idx+1}")
            axes[idx].axis("off")
        plt.suptitle("Step 3: Final 28x28 Centered Digits")
        plt.show()