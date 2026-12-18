from flask import Flask, request, render_template, send_from_directory, jsonify, send_file
from werkzeug.exceptions import RequestEntityTooLarge
from pdf2image import convert_from_bytes
import os
import io
import cv2
import numpy as np
from shapely.geometry import Polygon
from PIL import Image
import logging
import os.path as osp
import threading
from werkzeug.utils import secure_filename
from config import Config
from ai_room_analysis import AIAnalysisError, analyze_floorplan_page
from floorplan_text import (
    attach_ocr_to_rooms,
    extract_pdf_text_items,
    merge_text_items,
    room_detection_mismatch,
    select_ocr_review_items,
)
from ocr_room_labels import extract_room_text, extract_text_with_rapidocr, ocr_engine_available
from room_dimensions import extract_room_dimensions, summarise_rooms
from carpet_layout import STANDARD_ROLL_WIDTHS, DEFAULT_TRIM_M, plan_carpet, rooms_from_schedule

# Try to import pymupdf for PDF conversion without Poppler
try:
    import pymupdf
    FITZ_AVAILABLE = True
except ImportError:
    # Fallback to older fitz name
    try:
        import fitz as pymupdf
        FITZ_AVAILABLE = True
    except ImportError:
        pymupdf = None
        FITZ_AVAILABLE = False

# Configure logging
log_handlers = [logging.StreamHandler()]
if Config.LOG_FILE:
    os.makedirs(os.path.dirname(Config.LOG_FILE) or ".", exist_ok=True)
    log_handlers.append(logging.FileHandler(Config.LOG_FILE))

logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=log_handlers
)
logger = logging.getLogger(__name__)

# Optional ML dependencies
# Note: albumentations is not used by app.py itself, and importing it here can
# stall startup because of its optional compiled dependencies. We only enable ML
# features when the specific runtime pieces we need are actually importable.
try:
    import torch
except Exception as e:
    logger.warning('torch unavailable; ML segmentation will be disabled (%s)', e)
    torch = None

try:
    import segmentation_models_pytorch as smp
except Exception as e:
    logger.warning('segmentation_models_pytorch unavailable; ML segmentation will be disabled (%s)', e)
    smp = None

ML_AVAILABLE = torch is not None and smp is not None
if not ML_AVAILABLE:
    logger.warning('ML libraries not available; ML segmentation will be disabled')

app = Flask(__name__)

# Security: configuration
MAX_PDF_SIZE = Config.MAX_PDF_SIZE
app.config['MAX_CONTENT_LENGTH'] = MAX_PDF_SIZE
ALLOWED_EXTENSIONS = {'.pdf'}


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(error):
    return jsonify({'error': f'File too large (max {MAX_PDF_SIZE / 1024 / 1024:g}MB)'}), 413

# Ensure directories exist
BASE_DIR = os.path.dirname(__file__)
OUTPUT_DIR = os.path.join(BASE_DIR, Config.OUTPUT_DIR)
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

logger.info(f'Output directory: {OUTPUT_DIR}')
logger.info(f'Configuration: PDF_DPI={Config.PDF_DPI}, MIN_AREA_PX={Config.MIN_ROOM_AREA_PX}')

_model_lock = threading.Lock()
_model = None
_model_path = None


def _as_bool(value):
    """Parse form booleans without treating the string 'false' as true."""
    return str(value or '').strip().lower() in {'1', 'true', 'yes', 'on'}


def _get_ml_model(model_path):
    global _model, _model_path
    if _model is not None and _model_path == model_path:
        return _model
    with _model_lock:
        if _model is not None and _model_path == model_path:
            return _model
        device = torch.device(Config.ML_DEVICE if Config.ML_DEVICE == 'cuda' and torch.cuda.is_available() else 'cpu')
        model = smp.Unet(encoder_name=Config.ML_ENCODER, encoder_weights=None, in_channels=3, classes=1)
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state.get('state_dict', state))
        model.to(device)
        model.eval()
        _model = model
        _model_path = model_path
        logger.info('ML model loaded: %s on %s', model_path, device)
        return _model


def convert_pdf_to_images(
    pdf_bytes: bytes, dpi: int = 200, page_number: int | None = None
) -> list:
    """Convert PDF to images using PyMuPDF (pymupdf) or fallback to pdf2image.
    
    Args:
        pdf_bytes: PDF file content as bytes
        dpi: Resolution for conversion (default 200 DPI)
        page_number: Optional zero-based page index to render on its own.
        
    Returns:
        List of PIL Image objects (RGB mode)
    """
    # Try PyMuPDF first (no Poppler dependency)
    if FITZ_AVAILABLE:
        try:
            doc = pymupdf.open(stream=pdf_bytes, filetype='pdf')
            images = []
            zoom = dpi / 72.0  # 72 DPI is pymupdf default
            if page_number is not None and not 0 <= page_number < len(doc):
                raise ValueError(f'Page number must be between 1 and {len(doc)}.')
            page_numbers = (
                [page_number]
                if page_number is not None
                else range(len(doc))
            )
            for page_num in page_numbers:
                page = doc[page_num]
                mat = pymupdf.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                img_data = pix.tobytes('ppm')
                img = Image.open(io.BytesIO(img_data))
                images.append(img.convert('RGB'))
            doc.close()
            logger.info('Converted %d page(s) using PyMuPDF', len(images))
            return images
        except Exception as e:
            if isinstance(e, ValueError):
                raise
            logger.warning(f'PyMuPDF conversion failed, trying pdf2image: {e}')
    
    # Fallback to pdf2image (requires Poppler)
    try:
        conversion_options = {}
        if page_number is not None:
            conversion_options = {
                'first_page': page_number + 1,
                'last_page': page_number + 1,
            }
        images = convert_from_bytes(pdf_bytes, dpi=dpi, **conversion_options)
        logger.info(f'Converted {len(images)} pages using pdf2image')
        return images
    except Exception as e:
        error_msg = str(e).lower()
        if 'poppler' in error_msg or 'pdftoimage' in error_msg:
            raise RuntimeError(
                'PDF conversion failed: Poppler not found. '
                'PyMuPDF is installed but conversion failed. '
                'Please reinstall: pip install --upgrade PyMuPDF'
            )
        raise


_IMAGE_SIGNATURES = (b'\x89PNG\r\n\x1a\n', b'\xff\xd8\xff', b'II*\x00', b'MM\x00*', b'BM', b'RIFF')


def load_upload_page(file_bytes: bytes, page_number: int, dpi: int) -> tuple[Image.Image, bool]:
    """Return the requested page as an RGB image and whether the upload was a PDF.

    Accepts PDFs and common raster formats (PNG, JPEG, TIFF, BMP, WebP), so
    phone photos and screenshots of plans can be processed too.
    """
    if file_bytes.startswith(b'%PDF-'):
        images = convert_pdf_to_images(file_bytes, dpi=dpi, page_number=page_number)
        if not images:
            raise RuntimeError('PDF conversion produced no images')
        return images[0], True
    if not file_bytes.startswith(_IMAGE_SIGNATURES):
        raise TypeError('Upload a PDF or an image (PNG, JPG, TIFF, BMP or WebP).')
    image = Image.open(io.BytesIO(file_bytes))
    frames = getattr(image, 'n_frames', 1)
    if not 0 <= page_number < frames:
        raise ValueError(f'Page number must be between 1 and {frames}.')
    if frames > 1:
        image.seek(page_number)
    try:
        from PIL import ImageOps
        image = ImageOps.exif_transpose(image)
    except Exception:
        pass
    return image.convert('RGB'), False


def collect_page_text(
    pil_img: Image.Image, pdf_bytes: bytes | None = None, page_number: int = 0
) -> list[dict]:
    """Native PDF text plus whole-page and drawing-focused OCR for one page."""
    native_text_items = (
        extract_pdf_text_items(pdf_bytes, pil_img.size, page_number) if pdf_bytes else []
    )
    ocr_text_items = extract_room_text(pil_img)
    drawing_roi = find_floorplan_region(pil_img)
    if drawing_roi is not None:
        rotation_hint = next(
            (
                item.get('selected_page_rotation')
                for item in ocr_text_items
                if item.get('selected_page_rotation') is not None
            ),
            None,
        )
        focused_ocr_items = extract_text_with_rapidocr(
            pil_img,
            roi=drawing_roi,
            max_dimension=4000,
            rotation_hint=rotation_hint,
        )
        ocr_text_items = merge_text_items(ocr_text_items, focused_ocr_items)
    logger.info(
        'Native PDF text items=%d, OCR items=%d, drawing region=%s',
        len(native_text_items), len(ocr_text_items), drawing_roi,
    )
    return merge_text_items(native_text_items, ocr_text_items)


def fill_printed_sizes_from_schedule(rooms: list, schedule: list) -> None:
    """Give detected room polygons the printed size whose label sits inside them."""
    for room in rooms:
        if room.get('printed_dimensions'):
            continue
        try:
            polygon = Polygon(room['polygon'])
        except Exception:
            continue
        if not polygon.is_valid or polygon.area <= 0:
            continue
        for entry in schedule:
            box = entry.get('dimension_bbox')
            if not box or entry.get('length_m') is None or entry.get('_used'):
                continue
            centre = Polygon([(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]).centroid
            if polygon.contains(centre):
                entry['_used'] = True
                room['printed_dimensions'] = [{
                    'text': entry['dimension_text'],
                    'length_m': entry['length_m'],
                    'width_m': entry['width_m'],
                    'source': 'room_schedule',
                }]
                if not room.get('room_name') and entry.get('name'):
                    room['room_name'] = entry['name']
                break
    for entry in schedule:
        entry.pop('_used', None)


def detect_rooms(pil_img: Image.Image, min_area_px: int = None):
    """Detect rooms in a floorplan image using OpenCV contour detection.
    
    Args:
        pil_img: PIL Image object in RGB format
        min_area_px: Minimum contour area in pixels to consider as a room
    Returns:
        Tuple of (img_rgb, rooms) where rooms is a list of detected room dicts
    """
    if min_area_px is None:
        min_area_px = Config.MIN_ROOM_AREA_PX
    
    try:
        img = np.array(pil_img.convert("RGB"))
        original_img = img
        original_height, original_width = original_img.shape[:2]
        detection_scale = min(1.0, 4000.0 / max(original_height, original_width))
        if detection_scale < 1.0:
            img = cv2.resize(
                img,
                (max(1, round(original_width * detection_scale)), max(1, round(original_height * detection_scale))),
                interpolation=cv2.INTER_AREA,
            )
            min_area_px = max(1, int(min_area_px * detection_scale * detection_scale))
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        height, width = img.shape[:2]
        border_margin = 5

        # Detect the background polarity so the same extractor works for both
        # light-background plans (dark walls/rooms) and dark-background plans
        # (light rooms/annotations).
        background_is_dark = np.mean(blur) < 127
        if background_is_dark:
            _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Morphology to close gaps while keeping room geometry intact.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (Config.MORPHOLOGY_KERNEL_SIZE, Config.MORPHOLOGY_KERNEL_SIZE))
        closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        height, width = img.shape[:2]
        border_margin = 5
        min_component_width = max(10, int(0.002 * width))
        min_component_height = max(10, int(0.002 * height))

        binary = (th > 127).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

        rooms = []
        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            if area < min_area_px:
                continue

            left = stats[label, cv2.CC_STAT_LEFT]
            top = stats[label, cv2.CC_STAT_TOP]
            component_width = stats[label, cv2.CC_STAT_WIDTH]
            component_height = stats[label, cv2.CC_STAT_HEIGHT]

            # Skip full-page or border-touching components, which usually correspond to the outer frame rather than real rooms.
            if area > 0.8 * height * width:
                continue
            if left <= border_margin or top <= border_margin or left + component_width >= width - border_margin or top + component_height >= height - border_margin:
                continue
            if component_width < min_component_width or component_height < min_component_height:
                continue
            if component_width > 0.9 * width or component_height > 0.9 * height:
                continue

            component_mask = (labels == label).astype(np.uint8) * 255
            contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            cnt = max(contours, key=cv2.contourArea)
            if detection_scale < 1.0:
                cnt = np.round(cnt.astype(np.float32) / detection_scale).astype(np.int32)
            area = cv2.contourArea(cnt)
            if area < min_area_px:
                continue

            eps = Config.CONTOUR_EPSILON * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, eps, True)
            poly = [(int(p[0][0]), int(p[0][1])) for p in approx]
            if len(poly) >= 3:
                rooms.append({"polygon": poly, "area_px": area, "contour": cnt})
        
        logger.info(f'Detected {len(rooms)} rooms')
        return original_img, rooms
    except Exception as e:
        logger.exception('Room detection failed: %s', e)
        raise


def find_floorplan_region(pil_img: Image.Image) -> tuple[int, int, int, int] | None:
    """Estimate the main drawing viewport, excluding sheet notes/title blocks.

    Architectural sheets often contain large blank margins and dense schedules.
    The largest central cluster of dark drawing marks is a useful ROI hint; when
    it cannot be distinguished confidently, return None and use the full page.
    """
    image = np.asarray(pil_img.convert("RGB"))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    scale = min(1.0, 1600.0 / max(height, width))
    if scale < 1.0:
        gray = cv2.resize(
            gray,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    small_height, small_width = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, ink = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Join nearby marks, but avoid joining distant title blocks into the plan.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    clustered = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    clustered = cv2.dilate(
        clustered, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)), iterations=1
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(clustered, connectivity=8)
    page_area = small_width * small_height
    candidates = []
    for label in range(1, count):
        x, y, box_width, box_height, area = map(int, stats[label])
        box_area = box_width * box_height
        if box_area < page_area * 0.015 or box_area > page_area * 0.75:
            continue
        if box_width < small_width * 0.18 or box_height < small_height * 0.18:
            continue
        fill_ratio = area / box_area if box_area else 0
        if fill_ratio > 0.55:
            continue
        # Prefer central candidates; title blocks tend to sit at the edges.
        center_x = x + box_width / 2
        center_y = y + box_height / 2
        centrality = abs(center_x - small_width / 2) / small_width + abs(
            center_y - small_height / 2
        ) / small_height
        score = box_area * (1.0 - min(centrality, 0.9))
        candidates.append((score, x, y, box_width, box_height))

    if not candidates:
        return None
    _, x, y, box_width, box_height = max(candidates)
    pad_x = max(12, int(box_width * 0.04))
    pad_y = max(12, int(box_height * 0.04))
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(small_width, x + box_width + pad_x)
    bottom = min(small_height, y + box_height + pad_y)
    if scale < 1.0:
        left, top, right, bottom = (
            round(left / scale),
            round(top / scale),
            round(right / scale),
            round(bottom / scale),
        )
    return (left, top, right, bottom)


def ml_segment(pil_img: Image.Image, model_path: str = None, threshold: float = 0.5):
    """Run a segmentation model (if available) and return binary mask (uint8 0/255) same size as image.
    
    Args:
        pil_img: PIL Image object
        model_path: Path to model weights file
        threshold: Threshold for binary mask (0-1)
        
    Returns:
        Binary mask as numpy array or None if model not available
    """
    if not ML_AVAILABLE:
        logger.warning('ML libs not available; falling back to heuristic')
        return None
    if model_path is None:
        model_path = os.path.join(BASE_DIR, Config.ML_MODEL_PATH)
    if not osp.exists(model_path):
        logger.warning('Model file not found: %s', model_path)
        return None
    try:
        model = _get_ml_model(model_path)
    except Exception as e:
        logger.exception('Failed loading model: %s', e)
        return None

    img = np.array(pil_img.convert('RGB'))
    height, width = img.shape[:2]
    scale = min(1.0, Config.ML_MAX_DIM / max(height, width))
    if scale < 1.0:
        resized = cv2.resize(img, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    else:
        resized = img
    inp = resized.astype(np.float32) / 255.0
    inp = np.transpose(inp, (2, 0, 1))[None, ...]
    device = next(model.parameters()).device
    tensor = torch.from_numpy(inp).to(device)
    with torch.no_grad():
        out = model(tensor)
        out = torch.sigmoid(out)
        out_np = out[0, 0].cpu().numpy()
    mask = (out_np >= threshold).astype(np.uint8) * 255
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return mask


def draw_rooms(img_rgb: np.ndarray, rooms: list) -> np.ndarray:
    """Draw detected rooms as polygons on image.
    
    Args:
        img_rgb: RGB image as numpy array
        rooms: List of room dictionaries with 'polygon' key
        
    Returns:
        Image with drawn polygons
    """
    try:
        out = img_rgb.copy()
        for i, r in enumerate(rooms, start=1):
            pts = np.array(r["polygon"], np.int32)
            cv2.polylines(out, [pts], True, (0, 0, 255), 3)
            # label
            x, y = pts[0]
            cv2.putText(out, str(i), (int(x) + 5, int(y) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        return out
    except Exception as e:
        logger.exception('Failed to draw rooms: %s', e)
        raise


@app.route("/")
def index():
    return render_template("index.html", ai_available=bool(Config.OPENAI_API_KEY))


@app.route("/extract", methods=["POST"])
def extract():
    """Extract rooms from uploaded floorplan PDF."""
    try:
        f = request.files.get("pdf")
        if not f:
            logger.warning('No PDF file uploaded')
            return jsonify({'error': 'No PDF uploaded'}), 400

        use_ai = _as_bool(request.form.get('use_ai'))
        ai_unavailable_notice = None
        if use_ai and not Config.OPENAI_API_KEY:
            # Fall back to local OCR + detection instead of failing the upload.
            logger.warning('AI requested but OPENAI_API_KEY is not set; using local extraction')
            use_ai = False
            ai_unavailable_notice = (
                'AI-assisted extraction was requested but no OpenAI key is configured, '
                'so the plan was processed with local OCR instead.'
            )
        
        # Security: check file size and extension
        if f.content_length and f.content_length > MAX_PDF_SIZE:
            logger.warning(f'PDF file too large: {f.content_length} bytes')
            return jsonify({'error': f'File too large (max {MAX_PDF_SIZE / 1024 / 1024}MB)'}), 413
        
        # Physical dimensions require a verified scale. Empty means the user
        # will calibrate against a known printed dimension on the result page.
        try:
            pixels_per_meter_value = request.form.get("pixels_per_meter", "").strip()
            pixels_per_meter = float(pixels_per_meter_value) if pixels_per_meter_value else None
            if pixels_per_meter is not None and pixels_per_meter <= 0:
                return jsonify({'error': 'Pixels per meter must be greater than zero.'}), 400
        except (ValueError, TypeError):
            return jsonify({'error': 'Pixels per meter must be a valid number.'}), 400
        
        try:
            roll_width = float(request.form.get("roll_width", str(Config.DEFAULT_ROLL_WIDTH)))
            if roll_width <= 0:
                roll_width = Config.DEFAULT_ROLL_WIDTH
        except (ValueError, TypeError):
            roll_width = Config.DEFAULT_ROLL_WIDTH
        
        try:
            waste_pct = float(request.form.get("waste_pct", str(Config.DEFAULT_WASTE_PCT))) / 100.0
            if waste_pct < 0:
                waste_pct = Config.DEFAULT_WASTE_PCT / 100.0
        except (ValueError, TypeError):
            waste_pct = Config.DEFAULT_WASTE_PCT / 100.0
        
        try:
            tile_w = float(request.form.get("tile_w", "0"))
            tile_h = float(request.form.get("tile_h", "0"))
            tile_area = tile_w * tile_h if tile_w > 0 and tile_h > 0 else None
        except (ValueError, TypeError):
            tile_area = None

        pdf_bytes = f.read(MAX_PDF_SIZE + 1)
        if len(pdf_bytes) > MAX_PDF_SIZE:
            return jsonify({'error': f'File too large (max {MAX_PDF_SIZE / 1024 / 1024:g}MB)'}), 413
        # Convert the selected page (PDF) or load the image upload so the
        # selected page can be analyzed rather than only the cover sheet.
        try:
            try:
                requested_page = int(request.form.get("page_number", "1"))
            except (TypeError, ValueError):
                return jsonify({'error': 'Page number must be a whole number.'}), 400
            if requested_page < 1:
                return jsonify({'error': 'Page number must be at least 1.'}), 400
            page_number = requested_page - 1
            page_image, is_pdf = load_upload_page(pdf_bytes, page_number, Config.PDF_DPI)
            images = [page_image]
        except Exception as e:
            if isinstance(e, TypeError):
                return jsonify({'error': str(e)}), 400
            if isinstance(e, ValueError) and 'Page number' in str(e):
                return jsonify({'error': str(e)}), 400
            error_msg = str(e).lower()
            if 'poppler' in error_msg or 'pdftoimage' in error_msg:
                logger.error('PDF conversion failed: %s', e)
                return jsonify({
                    'error': 'PDF conversion failed. PyMuPDF is installed but conversion could not complete. '
                             'Try reinstalling: pip install --upgrade PyMuPDF'
                }), 500
            elif 'pdf' in error_msg or 'corrupt' in error_msg:
                logger.error('Invalid PDF file: %s', e)
                return jsonify({'error': 'Invalid or corrupted PDF file'}), 400
            else:
                logger.exception('PDF conversion failed: %s', e)
                return jsonify({'error': f'PDF conversion failed: {str(e)}'}), 500
        
        if len(images) == 0:
            logger.warning('No images extracted from PDF')
            return jsonify({'error': 'PDF conversion produced no images'}), 500
        
        pil_img = images[0]
        logger.info('Analyzing page %d: %s', requested_page, pil_img.size)

        # Combine selectable PDF text with OCR. Native text usually preserves
        # room names and dimensions more accurately; OCR supplies scanned plans.
        text_items = collect_page_text(pil_img, pdf_bytes if is_pdf else None, page_number)
        ocr_available = ocr_engine_available()
        ocr_review_items = select_ocr_review_items(text_items)
        # Room names paired with their printed sizes, independent of whether
        # room outlines can be segmented on this page.
        room_schedule = extract_room_dimensions(text_items, pil_img.size, image=pil_img)
        room_schedule_summary = summarise_rooms(room_schedule)
        logger.info(
            'OCR available=%s, merged text items=%d, schedule rooms=%d (sized %d)',
            ocr_available,
            len(text_items),
            room_schedule_summary['room_count'],
            room_schedule_summary['sized_room_count'],
        )

        # Optionally use ML segmentation if requested and model available
        use_ml = _as_bool(request.form.get('use_ml'))
        rooms = None
        ai_assisted = False
        room_extraction_warning = None
        if use_ai:
            try:
                ai_rooms = analyze_floorplan_page(
                    pil_img,
                    api_key=Config.OPENAI_API_KEY,
                    model=Config.OPENAI_MODEL,
                )
            except AIAnalysisError as error:
                logger.warning('AI room analysis failed: %s', error)
                return jsonify({'error': str(error)}), error.status_code

            rooms = []
            for room in ai_rooms:
                contour = np.asarray(room["polygon"], dtype=np.int32).reshape((-1, 1, 2))
                rooms.append({
                    **room,
                    "area_px": cv2.contourArea(contour),
                    "contour": contour,
                })
            ai_assisted = True
            img_rgb = np.array(pil_img.convert('RGB'))
            logger.info('OpenAI room analysis returned %d room(s)', len(rooms))
        elif use_ml:
            logger.info('Attempting ML segmentation')
            mask = ml_segment(pil_img, model_path=os.path.join(BASE_DIR, Config.ML_MODEL_PATH), threshold=Config.ML_THRESHOLD)
            if mask is not None:
                # Extract contours from mask
                try:
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    rooms = []
                    for cnt in contours:
                        area = cv2.contourArea(cnt)
                        if area < 2000:
                            continue
                        approx = cv2.approxPolyDP(cnt, 0.01 * cv2.arcLength(cnt, True), True)
                        poly = [(int(p[0][0]), int(p[0][1])) for p in approx]
                        if len(poly) >= 3:
                            rooms.append({'polygon': poly, 'area_px': area, 'contour': cnt})
                    logger.info(f'ML segmentation found {len(rooms)} rooms')
                except Exception as e:
                    logger.exception('ML contour extraction failed: %s', e)
                    rooms = None
            else:
                logger.info('ML segmentation unavailable, using heuristic')
        
        if rooms is None:
            logger.info('Using heuristic room detection')
            img_rgb, rooms = detect_rooms(pil_img)
            if room_detection_mismatch(len(rooms), text_items):
                room_extraction_warning = (
                    f'OCR found many room labels but segmentation detected only {len(rooms)} regions. '
                    'This room list may be incomplete. Add missing room boundaries or correct the polygons '
                    'before relying on totals.'
                )
            if len(rooms) > Config.MAX_HEURISTIC_ROOMS:
                logger.warning(
                    'Rejected heuristic result: detected %d candidates, maximum is %d',
                    len(rooms),
                    Config.MAX_HEURISTIC_ROOMS,
                )
                failure_message = (
                    f'Room boundaries could not be extracted reliably: the detector found {len(rooms)} fragments '
                    f'(limit {Config.MAX_HEURISTIC_ROOMS}). Room sizes printed on the plan are still listed below, but do not use '
                    'these fragments for room measurements. Try AI segmentation or correct the room outlines manually.'
                )
                preview_path = os.path.join(OUTPUT_DIR, 'annotated.png')
                pil_img.save(preview_path)
                return render_template(
                    'result.html',
                    results=[],
                    image_path='static/output/annotated.png',
                    pixels_per_meter=pixels_per_meter,
                    roll_width=roll_width,
                    ocr_available=ocr_available,
                    ocr_item_count=len(text_items),
                    ocr_review_items=ocr_review_items,
                    room_schedule=room_schedule,
                    room_schedule_summary=room_schedule_summary,
                    carpet_rooms=rooms_from_schedule(room_schedule),
                    roll_widths=STANDARD_ROLL_WIDTHS,
                    trim_m=DEFAULT_TRIM_M,
                    ai_unavailable_notice=ai_unavailable_notice,
                    room_extraction_error=failure_message,
                ), 422
        else:
            img_rgb = np.array(pil_img.convert('RGB'))

        # Attach extracted labels and printed dimensions to detected room
        # polygons. Keep them separate from scale-derived geometry so OCR text
        # is never confused with calibrated polygon measurements.
        rooms = attach_ocr_to_rooms(rooms, text_items)
        fill_printed_sizes_from_schedule(rooms, room_schedule)

        # Compute room dimensions using min-area-rect and plan carpet strips
        ROLL_WIDTH_M = roll_width
        results = []
        total_room_area_m2 = 0.0
        total_carpet_area_m2 = 0.0
        total_carpet_required_m = 0.0
        for i, r in enumerate(rooms, start=1):
            include_in_carpet = bool(r.get("include_in_carpet", True))
            area_px = float(abs(Polygon(r["polygon"]).area))
            # Get min area rect from contour
            try:
                rect = cv2.minAreaRect(r["contour"])
                (cx, cy), (w_px, h_px), ang = rect
                # length = longer side, width = shorter side
                length_px = max(w_px, h_px)
                width_px = min(w_px, h_px)
            except Exception as e:
                # Manual polygons may not have a contour; fit a rotated rect
                # from the polygon rather than an axis-aligned bbox.
                logger.debug(f'minAreaRect contour failed for room {i}: {e}')
                points = np.asarray(r["polygon"], dtype=np.float32).reshape((-1, 1, 2))
                (_, _), (side_a_px, side_b_px), _ = cv2.minAreaRect(points)
                length_px = max(side_a_px, side_b_px)
                width_px = min(side_a_px, side_b_px)

            if pixels_per_meter:
                area_m2 = area_px / (pixels_per_meter ** 2)
                length_m = length_px / pixels_per_meter
                width_m = width_px / pixels_per_meter
                total_room_area_m2 += area_m2
                if include_in_carpet:
                    total_carpet_area_m2 += area_m2

                strips_a = int(np.ceil(width_m / ROLL_WIDTH_M))
                total_len_a = strips_a * length_m
                strips_b = int(np.ceil(length_m / ROLL_WIDTH_M))
                total_len_b = strips_b * width_m

                if total_len_a < total_len_b or (total_len_a == total_len_b and strips_a <= strips_b):
                    chosen, strips, strip_len, total_len = 'A', strips_a, length_m, total_len_a
                else:
                    chosen, strips, strip_len, total_len = 'B', strips_b, width_m, total_len_b
                waste_area = (strips * strip_len * ROLL_WIDTH_M) - area_m2
                seams = max(0, strips - 1)
                if include_in_carpet:
                    total_carpet_required_m += total_len
                tiles_needed = int(np.ceil(area_m2 / tile_area)) if tile_area else None
            else:
                area_m2 = length_m = width_m = None
                chosen, strips, strip_len, total_len = None, None, None, None
                waste_area, seams, tiles_needed = None, None, None

            carpet_required = total_len

            results.append({
                "id": i,
                "room_name": r.get("room_name") or "",
                "ai_room_type": r.get("ai_room_type"),
                "ai_reason": r.get("ai_reason"),
                "ai_confidence": r.get("ai_confidence"),
                "ai_review_required": r.get("ai_review_required", False),
                "include_in_carpet": include_in_carpet,
                "area_m2": round(float(area_m2), 3) if area_m2 is not None else None,
                "length_m": round(float(length_m), 3) if length_m is not None else None,
                "width_m": round(float(width_m), 3) if width_m is not None else None,
                "printed_dimension_text": "; ".join(item["text"] for item in r.get("printed_dimensions", [])),
                "printed_length_m": next((item["length_m"] for item in r.get("printed_dimensions", []) if item.get("length_m") is not None), None),
                "printed_width_m": next((item["width_m"] for item in r.get("printed_dimensions", []) if item.get("width_m") is not None), None),
                "printed_measurements": [item for item in r.get("printed_dimensions", [])],
                "ocr_text": r.get("ocr_text", []),
                "detected_text": "; ".join(item["text"] for item in r.get("ocr_text", [])),
                "chosen_orientation": chosen,
                "strips": strips,
                "strip_length_m": round(float(strip_len), 3) if strip_len is not None else None,
                "carpet_required_m": round(float(carpet_required), 3) if carpet_required is not None else None,
                "waste_m2": round(float(waste_area), 3) if waste_area is not None else None,
                "seams": seams,
                "tiles_needed": tiles_needed,
                "polygon": r["polygon"],
            })

        out_img = draw_rooms(img_rgb, rooms)
        out_path = os.path.join(OUTPUT_DIR, "annotated.png")
        try:
            cv2.imwrite(out_path, cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))
            logger.info(f'Saved annotated image to {out_path}')
        except Exception as e:
            logger.exception(f'Failed to save annotated image: {e}')

        return render_template(
            "result.html",
            results=results,
            image_path="static/output/annotated.png",
            pixels_per_meter=pixels_per_meter,
            roll_width=ROLL_WIDTH_M,
            ocr_available=ocr_available,
            ocr_item_count=len(text_items),
            ocr_review_items=ocr_review_items,
            room_schedule=room_schedule,
            room_schedule_summary=room_schedule_summary,
            carpet_rooms=rooms_from_schedule(room_schedule),
            roll_widths=STANDARD_ROLL_WIDTHS,
            trim_m=DEFAULT_TRIM_M,
            ai_unavailable_notice=ai_unavailable_notice,
            ai_assisted=ai_assisted,
            total_room_area_m2=round(total_room_area_m2, 3),
            total_carpet_area_m2=round(total_carpet_area_m2, 3),
            total_carpet_required_m=round(total_carpet_required_m, 3),
            room_extraction_error=(
                room_extraction_warning if rooms and 'room_extraction_warning' in locals()
                else None if results
                else 'No room regions were detected. Draw room boundaries manually before using measurements.'
            ),
        )
    
    except RequestEntityTooLarge:
        return jsonify({'error': f'File too large (max {MAX_PDF_SIZE / 1024 / 1024:g}MB)'}), 413
    except Exception as e:
        logger.exception(f'Extract failed: {e}')
        return jsonify({'error': 'Processing failed'}), 500



@app.route('/api/room_dimensions', methods=['POST'])
def api_room_dimensions():
    """Return printed room names and sizes as JSON for a PDF or image upload.

    Form fields: ``pdf`` (file; PDFs and images accepted) and optional
    ``page_number`` (1-based). Without a page number, every page is read.
    """
    f = request.files.get('pdf') or request.files.get('file')
    if not f:
        return jsonify({'error': 'No file uploaded (field "pdf")'}), 400
    file_bytes = f.read(MAX_PDF_SIZE + 1)
    if len(file_bytes) > MAX_PDF_SIZE:
        return jsonify({'error': f'File too large (max {MAX_PDF_SIZE / 1024 / 1024:g}MB)'}), 413

    page_value = (request.form.get('page_number') or '').strip()
    try:
        if page_value:
            page_indexes = [int(page_value) - 1]
        elif file_bytes.startswith(b'%PDF-') and FITZ_AVAILABLE:
            with pymupdf.open(stream=file_bytes, filetype='pdf') as document:
                page_indexes = list(range(len(document)))
        else:
            page_indexes = [0]
    except ValueError:
        return jsonify({'error': 'Page number must be a whole number.'}), 400
    except Exception:
        return jsonify({'error': 'Invalid or corrupted PDF file'}), 400

    pages = []
    for page_index in page_indexes:
        try:
            page_image, is_pdf = load_upload_page(file_bytes, page_index, Config.PDF_DPI)
        except (TypeError, ValueError) as error:
            return jsonify({'error': str(error)}), 400
        except Exception as error:
            logger.exception('Could not load page %d: %s', page_index + 1, error)
            return jsonify({'error': 'Could not read the uploaded file'}), 400
        text_items = collect_page_text(page_image, file_bytes if is_pdf else None, page_index)
        rooms = extract_room_dimensions(text_items, page_image.size, image=page_image)
        rotation = next(
            (item.get('selected_page_rotation') for item in text_items
             if item.get('selected_page_rotation') is not None),
            0,
        )
        pages.append({
            'page_number': page_index + 1,
            'image_width': page_image.width,
            'image_height': page_image.height,
            'page_rotation': rotation,
            'text_item_count': len(text_items),
            'summary': summarise_rooms(rooms),
            'rooms': rooms,
        })

    all_rooms = [room for page in pages for room in page['rooms']]
    return jsonify({
        'source_file': f.filename,
        'ocr_available': ocr_engine_available(),
        'summary': summarise_rooms(all_rooms),
        'pages': pages,
    })


def _roll_width_from(value, default=None):
    try:
        width = float(value)
    except (TypeError, ValueError):
        return default if default is not None else Config.DEFAULT_ROLL_WIDTH
    return width if 0.5 <= width <= 6 else (default if default is not None else Config.DEFAULT_ROLL_WIDTH)


@app.route('/calculator')
def calculator():
    """Carpet calculator without an upload: type the room sizes in."""
    return render_template(
        'calculator.html',
        carpet_rooms=[],
        roll_width=Config.DEFAULT_ROLL_WIDTH,
        roll_widths=STANDARD_ROLL_WIDTHS,
        trim_m=DEFAULT_TRIM_M,
    )


@app.route('/api/carpet_plan', methods=['POST'])
def api_carpet_plan():
    """Linear metres of broadloom for a list of rooms.

    JSON body: {"rooms": [{"name", "length_m", "width_m", "include"}],
    "roll_width_m": 3.66 | 4.0 | any width in metres, "trim_m": 0.1}
    """
    data = request.get_json(silent=True) or {}
    rooms = data.get('rooms')
    if not isinstance(rooms, list):
        return jsonify({'error': 'Send "rooms" as a list of {name, length_m, width_m}.'}), 400
    if len(rooms) > 500:
        return jsonify({'error': 'Too many rooms (max 500).'}), 400
    try:
        roll = float(data.get('roll_width_m', Config.DEFAULT_ROLL_WIDTH))
        trim = float(data.get('trim_m', DEFAULT_TRIM_M))
    except (TypeError, ValueError):
        return jsonify({'error': 'Roll width and trim must be numbers.'}), 400
    if not 0.5 <= roll <= 6:
        return jsonify({'error': 'Roll width must be between 0.5 and 6 metres.'}), 400
    if not 0 <= trim <= 1:
        return jsonify({'error': 'Trim must be between 0 and 1 metre.'}), 400
    return jsonify(plan_carpet(rooms, roll, trim))


@app.route('/save_corrections', methods=['POST'])
def save_corrections():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'missing json'}), 400
    results_in = data.get('results')
    ppm = data.get('pixels_per_meter')
    try:
        ppm = float(ppm) if ppm is not None else None
    except Exception:
        ppm = None
    waste_pct = data.get('waste_pct', 0.10)
    try:
        waste_pct = float(waste_pct)
    except Exception:
        waste_pct = 0.1
    tile_w = data.get('tile_w')
    tile_h = data.get('tile_h')
    try:
        tile_w = float(tile_w) if tile_w not in (None, '') else None
        tile_h = float(tile_h) if tile_h not in (None, '') else None
        tile_area = tile_w * tile_h if tile_w and tile_h else None
    except Exception:
        tile_area = None
    # roll width from client (meters)
    roll_width = data.get('roll_width')
    try:
        roll_width = float(roll_width) if roll_width not in (None, '') else 3.66
    except Exception:
        roll_width = 3.66

    out_results = []
    csv_lines = [
        "room_id,room_name,include_in_carpet,area_m2,length_m,width_m,"
        "carpet_area_m2,estimated_roll_length_m,tiles_needed"
    ]
    from shapely.geometry import Polygon as ShapelyPoly
    for r in results_in:
        rid = r.get('id')
        poly = r.get('polygon')
        if not poly or len(poly) < 3:
            continue
        try:
            shp = ShapelyPoly(poly)
            area_px = float(abs(shp.area))
        except Exception:
            # fallback: 0
            area_px = 0.0
        area_m2 = None
        roll_length_m = None
        length_m = width_m = None
        tiles_needed = None
        if ppm:
            area_m2 = area_px / (ppm * ppm)
            try:
                points = np.asarray(poly, dtype=np.float32).reshape((-1, 1, 2))
                (_, _), (side_a_px, side_b_px), _ = cv2.minAreaRect(points)
                length_m = max(side_a_px, side_b_px) / ppm
                width_m = min(side_a_px, side_b_px) / ppm
                strips_a = max(1, int(np.ceil(width_m / roll_width)))
                length_a = strips_a * length_m
                strips_b = max(1, int(np.ceil(length_m / roll_width)))
                length_b = strips_b * width_m
                roll_length_m = min(length_a, length_b)
            except (ValueError, cv2.error):
                length_m = width_m = roll_length_m = None
            if tile_area:
                tiles_needed = int(np.ceil(area_m2 / tile_area))

        include_in_carpet = bool(r.get('include_in_carpet', True))
        carpet_area_m2 = area_m2 if include_in_carpet else 0.0
        selected_roll_length_m = roll_length_m if include_in_carpet else 0.0

        out_results.append({
            'id': rid,
            'room_name': r.get('room_name') or '',
            'include_in_carpet': include_in_carpet,
            'area_m2': round(area_m2, 3) if area_m2 is not None else None,
            'length_m': round(length_m, 3) if length_m is not None else None,
            'width_m': round(width_m, 3) if width_m is not None else None,
            'carpet_area_m2': round(carpet_area_m2, 3) if carpet_area_m2 is not None else None,
            'estimated_roll_length_m': round(selected_roll_length_m, 3) if selected_roll_length_m is not None else None,
            'tiles_needed': tiles_needed,
            'polygon': poly,
        })
        csv_lines.append(
            f"{rid},{r.get('room_name') or ''},{include_in_carpet},"
            f"{area_m2 if area_m2 is not None else ''},"
            f"{length_m if length_m is not None else ''},"
            f"{width_m if width_m is not None else ''},"
            f"{carpet_area_m2 if carpet_area_m2 is not None else ''},"
            f"{selected_roll_length_m if selected_roll_length_m is not None else ''},"
            f"{tiles_needed if tiles_needed is not None else ''}"
        )

    total_area_m2 = sum((room['area_m2'] or 0.0) for room in out_results)
    total_carpet_area_m2 = sum((room['carpet_area_m2'] or 0.0) for room in out_results)
    total_roll_length_m = sum((room['estimated_roll_length_m'] or 0.0) for room in out_results)

    # save CSV
    out_csv = os.path.join(OUTPUT_DIR, 'corrections.csv')
    try:
        with open(out_csv, 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(csv_lines))
        csv_url = os.path.join('static', 'output', 'corrections.csv')
    except Exception:
        csv_url = None

    return jsonify({
        'results': out_results,
        'total_area_m2': round(total_area_m2, 3),
        'total_carpet_area_m2': round(total_carpet_area_m2, 3),
        'total_estimated_roll_length_m': round(total_roll_length_m, 3),
        'csv': csv_url,
    })


@app.route('/optimize_orientations', methods=['POST'])
def optimize_orientations():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'missing json'}), 400
    rooms = data.get('rooms', [])
    # rooms: list of {id, length_m, width_m, roll_width}
    N = len(rooms)
    if N == 0:
        return jsonify({'rooms': []})

    # compute per-room options
    options = []
    for r in rooms:
        lid = r.get('id')
        length = float(r.get('length_m') or 0)
        width = float(r.get('width_m') or 0)
        roll = float(r.get('roll_width') or 3.66)
        # orientation A: strips = ceil(width/roll), strip_len = length
        strips_a = int(np.ceil(width / roll)) if roll > 0 else 0
        total_a = strips_a * length
        seams_a = max(0, strips_a - 1)
        # orientation B: strips = ceil(length/roll), strip_len = width
        strips_b = int(np.ceil(length / roll)) if roll > 0 else 0
        total_b = strips_b * width
        seams_b = max(0, strips_b - 1)
        options.append({'id': lid, 'length': length, 'width': width, 'roll': roll,
                        'A': {'strips': strips_a, 'strip_len': length, 'total_len': total_a, 'seams': seams_a},
                        'B': {'strips': strips_b, 'strip_len': width, 'total_len': total_b, 'seams': seams_b}})

    # brute force for small N
    best = None
    if N <= 16:
        # try all combinations
        for mask in range(1 << N):
            total_len = 0.0
            total_seams = 0
            for i in range(N):
                opt = options[i]
                chooseB = (mask >> i) & 1
                sel = opt['B'] if chooseB else opt['A']
                total_len += sel['total_len']
                total_seams += sel['seams']
            cand = (total_len, total_seams, mask)
            if best is None or (cand[0] < best[0]) or (cand[0] == best[0] and cand[1] < best[1]):
                best = cand
        chosen_mask = best[2]
    else:
        # greedy: choose per-room minimal total_len, break ties by seams
        chosen_mask = 0
        for i, opt in enumerate(options):
            a = opt['A']; b = opt['B']
            pickB = False
            if b['total_len'] < a['total_len'] or (b['total_len'] == a['total_len'] and b['seams'] < a['seams']):
                pickB = True
            if pickB:
                chosen_mask |= (1 << i)

    out_rooms = []
    for i, opt in enumerate(options):
        pickB = (chosen_mask >> i) & 1
        sel = opt['B'] if pickB else opt['A']
        out_rooms.append({'id': opt['id'], 'chosen': 'B' if pickB else 'A', 'strips': sel['strips'], 'strip_len': sel['strip_len'], 'total_len': sel['total_len'], 'seams': sel['seams']})

    total_len = sum(r['total_len'] for r in out_rooms)
    total_seams = sum(r['seams'] for r in out_rooms)
    return jsonify({'rooms': out_rooms, 'total_len': total_len, 'total_seams': total_seams})


if __name__ == "__main__":
    logger.info('Starting Flask app...')
    logger.info(f'Access at http://{Config.HOST}:{Config.PORT}/')
    app.run(debug=Config.DEBUG, host=Config.HOST, port=Config.PORT)
