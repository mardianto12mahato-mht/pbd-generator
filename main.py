import io
import json
import pdfplumber
import pandas as pd
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from pydantic import BaseModel

app = FastAPI(title="API Generator PBD RKJM RKT Pra-ARKAS")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client()

class RkjmItem(BaseModel):
    standar: str
    program: str
    y1: bool
    y2: bool
    y3: bool
    y4: bool

class RktItem(BaseModel):
    masalah: str
    akar: str
    benahi: str
    pj: str

class ArkasItem(BaseModel):
    kode: str
    kegiatan: str
    uraian: str
    vol: int
    satuan: str
    harga: int

class PbdOutput(BaseModel):
    rkjm: list[RkjmItem]
    rkt: list[RktItem]
    pra_arkas: list[ArkasItem]

@app.get("/")
def health_check():
    return {"status": "ok", "service": "PBD RKJM RKT Pra-ARKAS API"}

@app.post("/analyze-json")
async def analyze_json(
    pdf_file: UploadFile = File(...),
    excel_file: UploadFile = File(None)
):
    pdf_bytes = await pdf_file.read()
    extracted_text = ""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            extracted_text += (page.extract_text() or "") + "\n"

    excel_summary = ""
    if excel_file:
        excel_bytes = await excel_file.read()
        df = pd.read_excel(io.BytesIO(excel_bytes))
        excel_summary = df.head(50).to_string()

    prompt = f"""
    Anda adalah konsultan Perencanaan Berbasis Data (PBD) sekolah di Indonesia.
    Analisis data Rapor Pendidikan dan data pendukung berikut, lalu susun matriks RKJM (4 tahun), RKT (Identifikasi-Refleksi-Benahi), dan rincian anggaran Pra-ARKAS sesuai standar BOSP.
    
    Data Rapor Pendidikan (PDF):
    {extracted_text[:15000]}
    
    Data Pendukung (Excel):
    {excel_summary[:5000]}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": PbdOutput,
        },
    )
    return json.loads(response.text)
