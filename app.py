import io
import re
from datetime import datetime
from fractions import Fraction
import logging

import streamlit as st
from PIL import Image, ExifTags
import exifread
import piexif
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from geopy.geocoders import Nominatim

# -------------------- KONSTANTA & KONFIG --------------------
MODEL_ID = "cauchips/id-caption-meta"
SUPPORTED_TYPES = ["jpg", "jpeg", "png"]

st.set_page_config(
    page_title="Metadata-Integrated Image Captioning App",
    page_icon="📸",
    layout="wide"
)

logger = logging.getLogger(__name__)

# -------------------- MODEL (CACHE) --------------------
@st.cache_resource
def load_model_and_processor():
    """Memuat model dan processor (sekali)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    with st.spinner(f"Memuat model {MODEL_ID} ke {device.upper()}..."):
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            torch_dtype=torch_dtype
        ).to(device)
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    return model, processor, device

model, processor, device = load_model_and_processor()

# -------------------- UTIL: NORMALISASI METADATA --------------------
EXIF_TAGS = {v: k for k, v in ExifTags.TAGS.items()}  # map name -> tag if needed

def normalize_exif_keys(raw: dict) -> dict:
    """Normalisasi nama key EXIF ke format yang konsisten untuk digunakan di seluruh kode."""
    norm = {}
    for k, v in raw.items():
        # Pillow returns numeric tags sometimes; map them to names where possible
        try:
            key_name = ExifTags.TAGS.get(k, k) if isinstance(k, int) else str(k)
        except Exception:
            key_name = str(k)
        norm[str(key_name)] = v
    return norm

# -------------------- EKSTRAKSI METADATA --------------------
def get_all_metadata(pil_image: Image.Image, uploaded_bytes: io.BytesIO = None) -> dict:
    """
    Gabungkan metadata dari beberapa pustaka untuk cakupan maksimal.
    - pil_image: objek PIL Image (sudah dibuka)
    - uploaded_bytes: BytesIO dari file asli (dibutuhkan oleh exifread)
    """
    metadata = {}

    # 1) Pillow EXIF (getexif lebih aman daripada _getexif)
    try:
        exif = pil_image.getexif()
        if exif:
            pillow_exif = {ExifTags.TAGS.get(k, k): v for k, v in dict(exif).items()}
            metadata.update(normalize_exif_keys(pillow_exif))
    except Exception as e:
        logger.debug("Pillow EXIF error: %s", e)

    # 2) exifread (baca dari bytes jika tersedia)
    if uploaded_bytes is not None:
        try:
            uploaded_bytes.seek(0)
            tags = exifread.process_file(uploaded_bytes, details=False)
            exifread_data = {str(k): str(v) for k, v in tags.items()}
            metadata.update(exifread_data)
        except Exception as e:
            logger.debug("exifread error: %s", e)

    # 3) piexif (jika ada exif bytes in PIL info)
    try:
        exif_bytes = pil_image.info.get("exif")
        if exif_bytes:
            exif_data = piexif.load(exif_bytes)
            piexif_flat = {}
            for ifd, tags in exif_data.items():
                if ifd == "thumbnail":
                    continue
                for tag, val in tags.items():
                    try:
                        name = piexif.TAGS[ifd][tag]["name"]
                    except Exception:
                        name = f"{ifd}.{tag}"
                    piexif_flat[name] = val
            metadata.update({str(k): v for k, v in piexif_flat.items()})
    except Exception as e:
        logger.debug("piexif error: %s", e)

    # Normalisasi: ubah bytes ke string bila perlu
    for k, v in list(metadata.items()):
        if isinstance(v, bytes):
            try:
                metadata[k] = v.decode(errors="ignore")
            except Exception:
                metadata[k] = str(v)
        else:
            metadata[k] = v

    return metadata

# -------------------- PARSING GPS --------------------
def _rational_to_float(r):
    """Konversi tuple rational atau Fraction ke float."""
    try:
        if isinstance(r, (tuple, list)) and len(r) == 2:
            # ex: (num, den)
            return float(Fraction(int(r[0]), int(r[1])))
        if isinstance(r, (tuple, list)):
            return float(sum(Fraction(int(x[0]), int(x[1])) if isinstance(x, (tuple, list)) else Fraction(x) for x in r))
        if isinstance(r, Fraction):
            return float(r)
        return float(r)
    except Exception:
        # Jika item seperti exifread: '[(51, 1), (30, 1), (1234, 100)]' -- handle outside
        raise

def parse_gps_info(metadata: dict):
    """Mengurai GPS dari metadata. Mengembalikan (lat, lon) atau (None, None)."""
    try:
        # Kunci yang mungkin muncul
        lat_key_candidates = ["GPS GPSLatitude", "GPSLatitude", "GPSLatitudeRef", "GPS GPSLatitudeRef"]
        lon_key_candidates = ["GPS GPSLongitude", "GPSLongitude", "GPSLongitudeRef", "GPS GPSLongitudeRef"]

        # helper: ambil value dari beberapa kandidat
        def find_key(cands):
            for c in cands:
                if c in metadata:
                    return metadata[c]
            return None

        raw_lat = find_key(lat_key_candidates)
        raw_lon = find_key(lon_key_candidates)
        lat_ref = find_key(["GPS GPSLatitudeRef", "GPSLatitudeRef"]) or "N"
        lon_ref = find_key(["GPS GPSLongitudeRef", "GPSLongitudeRef"]) or "E"

        def parse_dms(value):
            # exifread returns list of Ratio objects as strings or tuples; Pillow may return tuple of tuples
            if value is None:
                return None
            # If value is a string that looks like list: "[ (51, 1), (30, 1), (1234, 100) ]"
            if isinstance(value, str) and value.startswith("["):
                parts = re.findall(r"\((\d+),\s*(\d+)\)", value)
                dms = [Fraction(int(n), int(d)) for n, d in parts]
                if len(dms) >= 3:
                    return float(dms[0] + dms[1] / 60 + dms[2] / 3600)
            # If value is list/tuple of rationals
            if isinstance(value, (list, tuple)):
                try:
                    nums = []
                    for v in value:
                        if isinstance(v, (tuple, list)) and len(v) == 2:
                            nums.append(Fraction(int(v[0]), int(v[1])))
                        else:
                            nums.append(Fraction(v))
                    if len(nums) >= 3:
                        return float(nums[0] + nums[1] / 60 + nums[2] / 3600)
                except Exception:
                    pass
            # If value is a single numeric
            try:
                return float(value)
            except Exception:
                return None

        lat = parse_dms(raw_lat)
        lon = parse_dms(raw_lon)
        if lat is None or lon is None:
            return None, None

        if str(lat_ref).strip().upper().startswith("S"):
            lat = -abs(lat)
        if str(lon_ref).strip().upper().startswith("W"):
            lon = -abs(lon)
        return lat, lon
    except Exception as e:
        logger.debug("parse_gps_info error: %s", e)
        return None, None

# -------------------- GEOCODER --------------------
geolocator = Nominatim(user_agent="photo_summary_app_streamlit_v4")
def get_location_name(lat, lon):
    if lat is None or lon is None:
        return "lokasi yang tidak diketahui"
    try:
        location = geolocator.reverse((lat, lon), language="id", timeout=10)
        return location.address if location else "lokasi yang tidak diketahui"
    except Exception:
        return "lokasi yang tidak diketahui"

# -------------------- PROMPT & SUMMARY --------------------
def build_prompt_from_metadata(metadata: dict) -> str:
    """Membentuk prompt dari metadata yang telah dinormalisasi."""
    # Ambil tanggal dari beberapa key yang mungkin ada
    date_keys = ["EXIF DateTimeOriginal", "DateTimeOriginal", "Image DateTime", "DateTime"]
    raw_date_str = None
    for k in date_keys:
        if k in metadata and metadata.get(k):
            raw_date_str = str(metadata.get(k))
            break

    time_str = "waktu yang tidak diketahui"
    if raw_date_str:
        # Exif biasanya "YYYY:MM:DD HH:MM:SS"
        try:
            date_obj = datetime.strptime(raw_date_str.split("\x00")[0], "%Y:%m:%d %H:%M:%S")
            month_map = {
                "January":"Januari","February":"Februari","March":"Maret","April":"April",
                "May":"Mei","June":"Juni","July":"Juli","August":"Agustus","September":"September",
                "October":"Oktober","November":"November","December":"Desember"
            }
            month_eng = date_obj.strftime("%B")
            time_str = date_obj.strftime(f"%d {month_map.get(month_eng, month_eng)} %Y pukul %H:%M")
        except Exception:
            # mungkin format berbeda; coba ekstrak angka saja
            m = re.search(r"(\d{4}):?(\d{2}):?(\d{2})\s+(\d{2}:\d{2})", raw_date_str)
            if m:
                time_str = f"{m.group(3)}-{m.group(2)}-{m.group(1)} pukul {m.group(4)}"
            else:
                time_str = "waktu yang tidak diketahui"

    device_info = metadata.get("Image Model") or metadata.get("Model") or metadata.get("Device") or "perangkat yang tidak diketahui"
    device_info = str(device_info).strip()

    lat, lon = parse_gps_info(metadata)
    location_str = get_location_name(lat, lon) if lat is not None else "lokasi yang tidak diketahui"

    prompt = f"<ID_CAPTION_META> Location: {location_str}; Device: {device_info}; Time: {time_str};"
    return prompt

def create_final_summary_and_details(metadata: dict, caption_text: str):
    """Siapkan summary & details terpisah."""
    # Resolusi
    width = metadata.get("Image ImageWidth") or metadata.get("ExifImageWidth") or metadata.get("ImageWidth")
    height = metadata.get("Image ImageLength") or metadata.get("ExifImageLength") or metadata.get("ImageLength")
    try:
        if width and height:
            resolution = f"{int(width)}x{int(height)} (~{(int(width) * int(height)) / 1e6:.1f} MP)"
        else:
            resolution = "tidak diketahui"
    except Exception:
        resolution = "tidak diketahui"

    lat, lon = parse_gps_info(metadata)
    maps_link = f"([Lihat di Peta](http://maps.google.com/maps?q={lat},{lon}))" if lat is not None else ""

    # Bersihkan caption: hapus bagian metadata yang mungkin ditambahkan otomatis seperti "Difoto di ..."
    cleaned_caption = caption_text.strip()
    # jika model menambahkan pola "Difoto di ..." hapus setelah itu
    cleaned_caption = re.split(r"\bDifoto di\b", cleaned_caption, flags=re.IGNORECASE)[0].strip()

    details = f"**Resolusi Foto:** {resolution} {maps_link}"
    return cleaned_caption, details

# -------------------- FUNGSI UTAMA ANALISIS --------------------
def analyze_image(pil_image: Image.Image, original_bytes: io.BytesIO = None):
    """Alur utama: ekstrak metadata -> buat prompt -> inferensi model -> penyajian hasil."""
    with torch.inference_mode():
        metadata = get_all_metadata(pil_image, uploaded_bytes=original_bytes)
        prompt = build_prompt_from_metadata(metadata)

        # Persiapan input ke processor/model
        inputs = processor(text=prompt, images=pil_image, return_tensors="pt", padding=True)
        # Pindahkan tensors ke device dan cocokkan dtype model
        pixel_values = inputs.get("pixel_values")
        input_ids = inputs.get("input_ids")

        if pixel_values is not None:
            pixel_values = pixel_values.to(model.dtype).to(device)
        if input_ids is not None:
            input_ids = input_ids.to(device)

        generated_ids = model.generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            max_new_tokens=128,
            num_beams=3
        )
        caption_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    summary, details = create_final_summary_and_details(metadata, caption_text)
    metadata_for_json = {str(k): str(v) for k, v in metadata.items()} if metadata else {"Info": "Tidak ada metadata."}
    return pil_image, summary, details, metadata_for_json

# -------------------- ANTARMUKA STREAMLIT --------------------
st.title("📸 Photo Summary & Caption Generator")
st.markdown("Dapatkan caption dan ringkasan lengkap dari foto Anda secara otomatis menggunakan AI.")

with st.sidebar:
    st.header("🖼️ Contoh Gambar")
    st.markdown("Klik untuk menganalisis gambar contoh.")
    if st.button("Gunakan Contoh 1"):
        try:
            img = Image.open("example1.jpg").convert("RGB")
            st.session_state.run_analysis_for = ("example", img, None)
        except FileNotFoundError:
            st.error("File 'example1.jpg' tidak ditemukan.")
    if st.button("Gunakan Contoh 2"):
        try:
            img = Image.open("example2.jpg").convert("RGB")
            st.session_state.run_analysis_for = ("example", img, None)
        except FileNotFoundError:
            st.error("File 'example2.jpg' tidak ditemukan.")

col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("1. Unggah Gambar")
    uploaded_file = st.file_uploader(
        "Seret atau klik untuk unggah gambar...",
        type=SUPPORTED_TYPES,
        label_visibility="collapsed"
    )

    analyze_button = st.button("✨ Analisis Gambar", type="primary", disabled=not uploaded_file)

    if uploaded_file:
        # tampilkan preview dari bytes (tidak memproses sampai tombol diklik)
        try:
            preview_img = Image.open(io.BytesIO(uploaded_file.getvalue())).convert("RGB")
            st.image(preview_img, caption="Gambar yang akan dianalisis.", use_column_width=True)
        except Exception as e:
            st.error("Tidak dapat menampilkan pratinjau gambar: " + str(e))

# Logika untuk contoh yang dipilih di sidebar
if 'run_analysis_for' in st.session_state and st.session_state.run_analysis_for:
    _, image_to_process, orig_bytes = st.session_state.run_analysis_for
    del st.session_state.run_analysis_for
    with st.spinner("Menganalisis gambar contoh..."):
        img, summary, details, metadata = analyze_image(image_to_process, original_bytes=orig_bytes)
        st.session_state.results = {"image": img, "summary": summary, "details": details, "metadata": metadata}
    st.experimental_rerun()

# Jika pengguna upload dan menekan analisis
if analyze_button and uploaded_file:
    try:
        raw_bytes = io.BytesIO(uploaded_file.getvalue())
        image = Image.open(raw_bytes).convert("RGB")
        with st.spinner("Menganalisis gambar Anda..."):
            img, summary, details, metadata = analyze_image(image, original_bytes=raw_bytes)
            st.session_state.results = {"image": img, "summary": summary, "details": details, "metadata": metadata}
        st.experimental_rerun()
    except Exception as e:
        st.error(f"Gagal menganalisis gambar: {e}")

with col2:
    st.subheader("2. Hasil Analisis")
    if 'results' in st.session_state:
        results = st.session_state.results
        st.image(results["image"], use_column_width=True)
        st.markdown("**Caption (ringkasan):**")
        st.markdown(results["summary"])
        st.markdown("---")
        st.markdown("**Detail Teknis:**")
        st.markdown(results["details"])
        with st.expander("Tampilkan Metadata Lengkap (EXIF)"):
            st.json(results["metadata"])
    else:
        st.info("Hasil analisis akan muncul di sini setelah Anda menekan tombol 'Analisis Gambar'.")
