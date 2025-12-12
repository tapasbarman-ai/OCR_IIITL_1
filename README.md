# Document OCR with EasyOCR (GPU Enhanced)

This project is a high-performance, layout-preserving OCR (Optical Character Recognition) pipeline designed to convert complex PDF documents into structured data. It extracts text, tables, figures, and equations while maintaining the original document layout.

**Key Update:** This project has been significantly upgraded from Tesseract to **EasyOCR** to leverage GPU acceleration, resulting in drastically improved inference times and higher accuracy, especially for non-English languages.

## 🚀 Key Features

*   **GPU Acceleration:** Utilizes EasyOCR with CUDA support for fast parallel processing.
*   **Layout Preservation:** Maintains the structural integrity of the document (paragraphs, headers).
*   **Multi-Modal Extraction:**
    *   **Text:** High-accuracy text recognition using EasyOCR.
    *   **Tables:** Detects and structures tables into HTML/Excel formats using YOLO and custom table structure recognition.
    *   **Figures:** Extracts images and figures from pages.
    *   **Equations:** Identifies and extracts mathematical equations.
*   **Smart Language Handling:** Automatically maps standard language codes (e.g., `hin`, `fra`) to EasyOCR-compatible models.
*   **Multiple Interfaces:**
    *   **Streamlit UI:** User-friendly web interface for file uploads and visualization.
    *   **FastAPI:** REST endpoints for integration into other services.
    *   **CLI:** Direct script execution for batch processing.

## 🛠️ Project Structure

```
Ocr-IIITL/
├── app.py              # Streamlit Web Application entry point
├── main.py             # CLI entry point for manual testing/batch scripts
├── Rest_api.py         # FastAPI backend for API integration
├── perform_ocr.py      # Core pipeline orchestration logic
├── config.py           # Configuration settings
├── viewer.py           # Streamlit utility to visualize output results
├── test11.py           # Comprehensive testing and benchmarking script
├── figures/            # Figure detection module (YOLO-based)
├── tables/             # Table detection and structure recognition module
├── equations/          # Equation detection module
├── data/               # Directory for finding input data
├── reports/            # Generated benchmark reports
└── uploads/            # Temp storage for API uploads
```

## 📋 Prerequisites

*   **OS:** Windows / Linux / MacOS
*   **Python:** 3.10+
*   **GPU (Recommended):** NVIDIA GPU with CUDA installed (for best performance with EasyOCR).

## 🔧 Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd Ocr-IIITL
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv .venv
    ```

3.  **Activate the environment:**
    *   **Windows:** `.\.venv\Scripts\activate`
    *   **Linux/Mac:** `source .venv/bin/activate`

4.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    pip install easyocr  # Ensure easyocr is installed explicitly if not in requirements
    ```

    *Note: For GPU support, ensure you install the CUDA-enabled version of PyTorch. EasyOCR should handle this, but if you face issues, refer to the [PyTorch website](https://pytorch.org/get-started/locally/).*

## 💡 Usage

### 1. Using the Web UI (Streamlit)
The easiest way to use the tool.
```bash
streamlit run app.py
```
*   Open your browser at `http://localhost:8502`.
*   Upload a PDF, select options (Tables/Figures/Equations), and click "Get OCR".
*   Download the result as a ZIP file.

![Streamlit UI Interface](resources/streamlit_ui.png)

### 2. Using the REST API
Start the FastAPI server:
```bash
uvicorn Rest_api:app --reload
```
*   The API will be available at `http://127.0.0.1:8000`.
*   Endpoint: `POST /process-pdf/` provides programmatic access to the OCR pipeline.

### 3. Command Line Interface (CLI)
Edit `main.py` to set your input file path and languages, then run:
```bash
python main.py
```

## 📊 Performance & Benchmarking

The transition to EasyOCR was driven by the need for speed and better multi-language support.

*   **Tesseract:** CPU-bound, slower on large documents, requires complex config for mixed languages.
*   **EasyOCR (Current):** GPU-accelerated, efficient batch processing, superior accuracy on Indic languages and complex layouts.

You can run benchmarks using the included test script:
```bash
python test11.py <image_folder> <text_folder> <language>
```

## 📝 Configuration
*   **Language Support:** The system automatically maps Tesseract-style language codes (like `eng`, `hin`, `ben`) to EasyOCR codes (`en`, `hi`, `bn`). See `perform_ocr.py` for the full mapping table.
*   **Models:** Place specific model weights in:
    *   `tables/model/` (for Table Transformer/YOLO)
    *   `figures/model/` (automatically downloaded via HuggingFace if missing)

## 🤝 Contribution
Feel free to submit issues and pull requests to improve the pipeline, add new language mappings, or enhance the table structure recognition.

---
*Created by [Your Name/Team]*
