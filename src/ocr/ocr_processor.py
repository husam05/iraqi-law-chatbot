"""OCR processor for scanned Arabic legal documents."""
import io
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from loguru import logger

try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    HAS_EASYOCR = False
    logger.warning("easyocr not installed")

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    logger.warning("PIL not installed")

try:
    import fitz  # PyMuPDF
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False


@dataclass
class OCRResult:
    """Result from OCR processing."""

    text: str
    confidence: float
    language: str
    page_number: int = 1
    bounding_boxes: list = None  # List of (bbox, text, confidence)


class OCRProcessor:
    """OCR processor optimized for Arabic legal documents."""

    SUPPORTED_LANGUAGES = ["ar", "en", "ku"]

    def __init__(
        self,
        languages: list[str] = None,
        gpu: bool = True,
    ):
        """Initialize OCR processor.

        Args:
            languages: List of languages to recognize
            gpu: Whether to use GPU acceleration
        """
        if not HAS_EASYOCR:
            raise ImportError(
                "easyocr is required. Install with: pip install easyocr"
            )

        self.languages = languages or ["ar", "en"]
        self.gpu = gpu

        logger.info(f"Initializing EasyOCR with languages: {self.languages}")
        self.reader = easyocr.Reader(
            self.languages,
            gpu=gpu,
        )
        logger.info("EasyOCR initialized")

    def process_image(
        self,
        image_path: Path | str | Image.Image,
        detail: int = 1,
    ) -> OCRResult:
        """Process a single image.

        Args:
            image_path: Path to image or PIL Image object
            detail: Detail level (0=simple, 1=standard)

        Returns:
            OCRResult with extracted text
        """
        logger.info(f"Processing image: {image_path if isinstance(image_path, (str, Path)) else 'PIL Image'}")

        # Read image
        if isinstance(image_path, (str, Path)):
            image = str(image_path)
        else:
            image = image_path

        # Run OCR
        results = self.reader.readtext(
            image,
            detail=detail,
            paragraph=True,
        )

        # Extract text and confidence
        if detail == 0:
            # Simple mode: just text
            text = "\n".join(results)
            confidence = 1.0
            bboxes = None
        else:
            # Standard mode: bounding boxes + text + confidence
            texts = []
            confidences = []
            bboxes = []

            for bbox, text, conf in results:
                texts.append(text)
                confidences.append(conf)
                bboxes.append((bbox, text, conf))

            text = "\n".join(texts)
            confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return OCRResult(
            text=text,
            confidence=confidence,
            language=self.languages[0],
            bounding_boxes=bboxes,
        )

    def process_pdf(
        self,
        pdf_path: Path | str,
        dpi: int = 300,
        pages: list[int] = None,
    ) -> list[OCRResult]:
        """Process a scanned PDF document.

        Args:
            pdf_path: Path to PDF file
            dpi: Resolution for rendering pages
            pages: Specific pages to process (1-indexed), None for all

        Returns:
            List of OCRResult, one per page
        """
        if not HAS_FITZ:
            raise ImportError("PyMuPDF is required for PDF processing")

        logger.info(f"Processing PDF: {pdf_path}")

        pdf_path = Path(pdf_path)
        doc = fitz.open(pdf_path)

        results = []
        page_nums = pages or range(1, len(doc) + 1)

        for page_num in page_nums:
            if page_num < 1 or page_num > len(doc):
                logger.warning(f"Invalid page number: {page_num}")
                continue

            page = doc[page_num - 1]

            # Render page to image
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = page.get_pixmap(matrix=mat)

            # Convert to PIL Image
            img_data = pix.tobytes("png")
            image = Image.open(io.BytesIO(img_data))

            # Process with OCR
            result = self.process_image(image)
            result.page_number = page_num

            results.append(result)
            logger.info(f"Processed page {page_num}/{len(doc)}")

        doc.close()
        return results

    def preprocess_image(
        self,
        image: Image.Image,
        deskew: bool = True,
        denoise: bool = True,
        binarize: bool = True,
    ) -> Image.Image:
        """Preprocess image for better OCR accuracy.

        Args:
            image: Input PIL Image
            deskew: Correct skew/rotation
            denoise: Apply denoising
            binarize: Convert to binary (black/white)

        Returns:
            Preprocessed image
        """
        try:
            import cv2
            import numpy as np
        except ImportError:
            logger.warning("OpenCV not available for preprocessing")
            return image

        # Convert to numpy array
        img_array = np.array(image)

        # Convert to grayscale
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array

        # Denoise
        if denoise:
            gray = cv2.fastNlMeansDenoising(gray)

        # Binarize (Otsu's thresholding)
        if binarize:
            _, gray = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

        # Deskew
        if deskew:
            coords = np.column_stack(np.where(gray > 0))
            if len(coords) > 0:
                angle = cv2.minAreaRect(coords)[-1]
                if angle < -45:
                    angle = 90 + angle

                if abs(angle) > 0.5:  # Only rotate if skew is significant
                    (h, w) = gray.shape
                    center = (w // 2, h // 2)
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    gray = cv2.warpAffine(
                        gray, M, (w, h),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE
                    )

        return Image.fromarray(gray)

    def detect_text_regions(
        self,
        image: Image.Image,
    ) -> list[tuple[int, int, int, int]]:
        """Detect text regions in an image.

        Args:
            image: Input image

        Returns:
            List of bounding boxes (x, y, width, height)
        """
        results = self.reader.readtext(
            image,
            detail=1,
            paragraph=False,
        )

        regions = []
        for bbox, _, _ in results:
            # Convert polygon to rectangle
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            x = min(xs)
            y = min(ys)
            w = max(xs) - x
            h = max(ys) - y
            regions.append((int(x), int(y), int(w), int(h)))

        return regions


class HybridExtractor:
    """Hybrid text extractor that uses direct extraction first, OCR as fallback."""

    def __init__(
        self,
        ocr_processor: Optional[OCRProcessor] = None,
        ocr_threshold: float = 0.3,
    ):
        """Initialize hybrid extractor.

        Args:
            ocr_processor: OCR processor instance
            ocr_threshold: Ratio threshold for triggering OCR
        """
        self.ocr_processor = ocr_processor
        self.ocr_threshold = ocr_threshold

    def extract_from_pdf(
        self,
        pdf_path: Path | str,
    ) -> tuple[str, bool]:
        """Extract text from PDF, using OCR if needed.

        Args:
            pdf_path: Path to PDF file

        Returns:
            Tuple of (extracted_text, used_ocr)
        """
        if not HAS_FITZ:
            raise ImportError("PyMuPDF is required")

        pdf_path = Path(pdf_path)
        doc = fitz.open(pdf_path)

        # First try direct text extraction
        texts = []
        total_chars = 0

        for page in doc:
            text = page.get_text("text")
            texts.append(text)
            total_chars += len(text.strip())

        doc.close()

        # Estimate expected characters based on page count
        expected_chars = len(doc) * 500  # Rough estimate

        # Check if we got enough text
        extraction_ratio = total_chars / expected_chars if expected_chars > 0 else 0

        if extraction_ratio >= self.ocr_threshold:
            # Direct extraction successful
            return "\n\n".join(texts), False

        # Fall back to OCR
        if self.ocr_processor is None:
            logger.warning("OCR not available, returning sparse text")
            return "\n\n".join(texts), False

        logger.info(f"Using OCR for {pdf_path.name} (extraction ratio: {extraction_ratio:.2f})")

        ocr_results = self.ocr_processor.process_pdf(pdf_path)
        ocr_texts = [r.text for r in ocr_results]

        return "\n\n".join(ocr_texts), True
