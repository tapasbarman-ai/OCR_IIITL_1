from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
import shutil
import os
import uuid
import zipfile
from perform_ocr import pdf_to_txt

app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/process-pdf/")
async def process_pdf(
    file: UploadFile = File(...),
    outputsetname: str = Form(...),
    lang: str = Form(...),
    enable_tables: bool = Form(True),
    enable_equations: bool = Form(True),
    enable_figures: bool = Form(True)
):
    # Validation
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    unique_filename = f"{uuid.uuid4()}_{file.filename}"
    input_file_path = os.path.join(UPLOAD_DIR, unique_filename)
    with open(input_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        output_dir = pdf_to_txt(
            input_file_path,
            outputsetname,
            lang,
            enable_tables,
            enable_equations,
            enable_figures
        )
        zipfile_name = f"{output_dir}.zip"
        with zipfile.ZipFile(zipfile_name, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(output_dir):
                for filename in files:
                    file_path = os.path.join(root, filename)
                    arcname = os.path.relpath(file_path, output_dir)
                    zf.write(file_path, arcname)

        return FileResponse(
            zipfile_name,
            media_type="application/zip",
            filename=f"{outputsetname}.zip"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        try:
            os.remove(input_file_path)
        except Exception:
            pass

@app.get("/")
def read_root():
    return {"status": "Server running"}
