# Databricks notebook source
dbutils.library.restartPython()

# COMMAND ----------

import os, json, yaml, re, hashlib, time, logging
from typing import Dict, List, Tuple, Optional, Any

import pandas as pd
import gradio as gr
from docx import Document
from openai import OpenAI  # OpenAI-compatible for Databricks Model Serving

# Optional libs
try:
    import requests
except Exception:
    requests = None

try:
    import numpy as np
except Exception:
    np = None

try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

# Spark
from pyspark.sql import SparkSession
from pyspark.sql import types as T
spark = SparkSession.builder.getOrCreate()

# -------------------
# LOGGING
# -------------------
logger = logging.getLogger("deviation_app_managed_delta_sync")
logger.setLevel(logging.INFO)
if not logger.handlers:
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s - %(message)s"))
    logger.addHandler(stream_handler)
logging.getLogger("py4j").setLevel(logging.ERROR)


# COMMAND ----------

# -------------------
# CONFIG (env-driven)
# -------------------

def load_config(path):
    """
    Read YAML config from the given path.
    """
    with open(path, 'r') as file:
        config = yaml.safe_load(file)
    return config

# Load config from your Workspace path
config = load_config("/Workspace/Users/shashank.pandey9@gilead.com/MADI/Testing/config_test.yml")

# Pull required settings
unity_catalog = config['CATALOG']
schema = config['DATABASE']

# Structured data (CSV) is optional; leave empty to rely on uploaded docs
CSV_PATH = os.getenv("CSV_PATH", "/Workspace/Users/shashank.pandey9@gilead.com/MADI/Deviation/Deviation_Summary/QE_Agentic AI_Internal Deviation_Not Equals to Closed State (1) (1).csv").strip()

# Optional default document path (DOCX/PDF) when no upload is provided
DOCX_PATH = os.getenv("DOCX_PATH", "/Workspace/Users/shashank.pandey9@gilead.com/MADI/Deviation/Deviation_Summary/QE 247916 DVID-1472 Computerized Systems GVault QMS CC Module.docx").strip()

DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "").strip()
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "").strip()
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "databricks-claude-sonnet-4").strip()
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1200").replace(",", ""))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))

# Vector Search (Delta Sync, MANAGED embeddings)
VS_ENDPOINT_NAME = os.getenv("VS_ENDPOINT_NAME", "vector-db-deviation-summary").strip()
VECTOR_SEARCH_INDEX = f"commercial-dataforensic-pap-tst.genai_platform_test.vector_db_index_table" #os.getenv("VECTOR_SEARCH_INDEX", "").strip()      # if blank, derive
VS_PIPELINE_TYPE = os.getenv("VS_PIPELINE_TYPE", "CONTINUOUS").strip().upper()  # or TRIGGERED
VS_EMBEDDING_INGEST_MODEL = os.getenv("VS_EMBEDDING_INGEST_MODEL", "databricks-bge-large-en").strip()  # required for managed
VS_EMBEDDING_QUERY_MODEL  = os.getenv("VS_EMBEDDING_QUERY_MODEL", "databricks-bge-large-en").strip()   # optional

# Delta Sync table (Unity Catalog): e.g., commercial.catalog.schema.doc_chunks
DELTA_SYNC_TABLE = f"`{unity_catalog}`.`{schema}`.document_chunks" #os.getenv("DELTA_SYNC_TABLE", "").strip()            # REQUIRED (catalog.schema.table)

INDEX_READY_SENTINEL = f"/dbfs/tmp/vs_ready_{VECTOR_SEARCH_INDEX.replace(".", "_")}.flag"

# Behavior flags
EMBED_SIM_THRESHOLD = 0.12
STRICT_STRUCTURED_ID = True
INGEST_ON_UPLOAD = True   # when a doc is provided, ingest to Delta for VS

# Globals
global_df: Optional[pd.DataFrame] = None


# COMMAND ----------

# -------------------
# PATH RESOLUTION
# -------------------
try:
    dbutils  # type: ignore
except NameError:
    from pyspark.dbutils import DBUtils
    dbutils = DBUtils(spark)  # type: ignore

def _resolve_any_path(p: str) -> str:
    """
    Resolve a Databricks Workspace/DBFS/local path to a local filesystem path
    readable by python-docx / PyMuPDF.
    Supports:
      - '/Workspace/...'
      - 'dbfs:/...'
      - '/dbfs/...'
      - regular local paths
    Returns the resolved local path, or original if already local.
    """
    logger.info("_resolve_any_path: start | p=%s", p)
    if not p:
        return p
    p = p.strip()

    # Map Workspace Files to /dbfs/tmp (copy-once)
    if p.startswith("/Workspace/"):
        base = os.path.basename(p)
        h = hashlib.sha1(p.encode()).hexdigest()[:8]
        tmp_dbfs = f"/dbfs/tmp/wsfile_{h}_{base}"
        try:
            dbutils.fs.cp(f"file:{p}", f"file:{tmp_dbfs}", True)
            return tmp_dbfs
        except Exception as e:
            logger.warning("Workspace path copy failed (%s); attempting fallbacks", e)

    # dbfs:/ -> /dbfs/...
    if p.startswith("dbfs:/"):
        return "/dbfs/" + p[len("dbfs:/"):]

    # file:/dbfs/... -> /dbfs/...
    if p.startswith("file:/dbfs/"):
        return p[len("file:"):]

    return p

def norm_path(path: str) -> str:
    """Normalize slashes in a path string."""
    logger.info("norm_path: start | path=%s", path)
    return path.replace("\\", "/") if path else path

def safe_exists(path: str) -> bool:
    """Best-effort os.path.exists wrapper."""
    logger.info("safe_exists: start | path=%s", path)
    try:
        return bool(path) and os.path.exists(path)
    except Exception:
        return False

def parse_fqn(fqn: str) -> Tuple[str, str, str]:
    """
    Parse a Unity Catalog FQN like catalog.schema.table -> (catalog, schema, table).
    Raises if malformed.
    """
    logger.info("parse_fqn: start | fqn=%s", fqn)
    parts = (fqn or "").split(".")
    if len(parts) != 3:
        raise ValueError(f"Expect 'catalog.schema.table', got: {fqn}")
    return parts[0], parts[1], parts[2]


# COMMAND ----------

# -------------------
# CSV LOAD + RECORDS
# -------------------
def load_csv() -> pd.DataFrame:
    """
    Load structured CSV once into memory. Raises if CSV_PATH unset/missing.
    Caches into global_df.
    """
    logger.info("load_csv: start | CSV_PATH=%s", CSV_PATH)
    global global_df
    if not CSV_PATH:
        raise FileNotFoundError("CSV_PATH is not set.")
    if global_df is None:
        path = norm_path(_resolve_any_path(CSV_PATH))
        logger.info("load_csv: resolved path=%s", path)
        if not safe_exists(path):
            raise FileNotFoundError(f"No CSV at {path}")
        global_df = pd.read_csv(path, dtype=str, encoding='utf-8', encoding_errors='replace').fillna("")
        logger.info("load_csv: loaded shape=%s", global_df.shape)
    return global_df

def build_records_from_flat(df: pd.DataFrame) -> Dict[str, Dict[str, str]]:
    """
    Convert a flat table (must contain 'Record ID') into a dict keyed by 'Record ID'.
    Returns dict[record_id] = row_as_str_dict.
    """
    logger.info("build_records_from_flat: start | rows=%d cols=%d", *df.shape)
    if "Record ID" not in df.columns:
        raise ValueError("CSV must contain a 'Record ID' column.")
    records: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        rec = row.to_dict()
        rid = str(rec.get("Record ID", "")).strip()
        if rid:
            records[rid] = {k: str(v) for k, v in rec.items()}
    logger.info("build_records_from_flat: built=%d", len(records))
    return records

def select_record_by_exact_id(records: Dict[str, Dict[str, str]], user_query: str) -> Optional[Dict[str, str]]:
    """
    Return a record only if its 'Record ID' appears in user_query,
    allowing separators like QE-1234 / QE 1234 / QE_1234.
    """
    logger.info("select_record_by_exact_id: start | query=%s", user_query)
    q = (user_query or "").lower()
    for rid in records.keys():
        patterns = [rid.lower(), rid.lower().replace("-", " "), rid.lower().replace("_", " ")]
        if any(p in q for p in patterns):
            logger.info("select_record_by_exact_id: hit rid=%s", rid)
            return records[rid]
    return None

def select_record(records: Dict[str, Dict[str, str]], user_query: str) -> Optional[Dict[str, str]]:
    """Select a likely record via ID hit or keyword overlap. Returns (best_record, score)."""
    q = (user_query or "").lower()
    for rid in records:
        if rid.lower() in q:
            logger.info("Exact match for Record ID: %s", rid)
            return records[rid], 999
    tokens = [t for t in re.findall(r"\w+", q) if len(t) >= 3]
    best, best_score = {}, -1
    for _, rec in records.items():
        blob = " ".join(str(v).lower() for v in rec.values())
        score = sum(1 for t in tokens if t in blob)
        if score > best_score:
            best_score, best = score, rec
    if best:
        logger.info("Keyword-selected Record ID: %s (score=%s)", best.get('Record ID', 'N/A'), best_score)
    return best, best_score


def is_record_id_like(text: str) -> bool:
    """
    Quick pattern check for IDs like QE-1234 / DEV-567 / CAPA-89 / INC-101.
    """
    logger.info("is_record_id_like: start | text_len=%d", len(text) if text else 0)
    if not text:
        return False
    patterns = [r"\bQE[-_]?\d{3,}\b", r"\bDEV[-_]?\d{3,}\b", r"\bCAPA[-_]?\d{2,}\b", r"\bINC[-_]?\d{3,}\b"]
    return any(re.search(p, text, flags=re.I) for p in patterns)


# COMMAND ----------

# -------------------
# DOCX/PDF EXTRACTION
# -------------------
def read_docx_text(docx_path: str) -> str:
    """
    Extract text from DOCX (paragraphs + simple table rows). Returns a single string.
    """
    rp = _resolve_any_path(docx_path)
    logger.info("read_docx_text: start | path=%s", rp)
    doc = Document(rp)
    parts: List[str] = []
    for p in doc.paragraphs:
        txt = (p.text or "").strip()
        if txt:
            parts.append(txt)
    for t in doc.tables:
        for row in t.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
            if row_text:
                parts.append(" | ".join(row_text))
    return "\n".join(parts)

def read_pdf_text(pdf_path: str) -> str:
    """
    Extract text from PDF using PyMuPDF if available; else a best-effort byte decode.
    Returns a single string (may be empty for image-only scans).
    """
    rp = _resolve_any_path(pdf_path)
    logger.info("read_pdf_text: start | path=%s | pymupdf=%s", rp, bool(fitz))
    if fitz is not None:
        out: List[str] = []
        with fitz.open(rp) as doc:
            for page in doc:
                out.append(page.get_text("text"))
        return "\n".join([p.strip() for p in out if p and p.strip()])
    try:
        with open(rp, "rb") as f:
            data = f.read()
        txt = re.sub(rb"[^\x09\x0A\x0D\x20-\x7E]", b" ", data)
        return re.sub(r"\s+", " ", txt.decode("latin-1", errors="ignore"))
    except Exception:
        return ""

def read_docx_text_from_bytes(data: bytes) -> str:
    """
    Extract DOCX text from a bytes buffer (upload stream).
    """
    logger.info("read_docx_text_from_bytes: start | size=%d", len(data) if data else 0)
    from io import BytesIO
    from docx import Document as _Doc
    doc = _Doc(BytesIO(data))
    parts: List[str] = []
    for p in doc.paragraphs:
        if p.text and p.text.strip():
            parts.append(p.text.strip())
    for t in doc.tables:
        for row in t.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
            if row_text:
                parts.append(" | ".join(row_text))
    return "\n".join(parts)

def read_pdf_text_from_bytes(data: bytes) -> str:
    """
    Extract PDF text from a bytes buffer (upload stream).
    """
    logger.info("read_pdf_text_from_bytes: start | size=%d | pymupdf=%s", len(data) if data else 0, bool(fitz))
    if fitz is not None:
        out: List[str] = []
        with fitz.open(stream=data, filetype="pdf") as doc:
            for page in doc:
                out.append(page.get_text("text"))
        return "\n".join([p.strip() for p in out if p and p.strip()])
    try:
        txt = re.sub(rb"[^\x09\x0A\x0D\x20-\x7E]", b" ", data)
        return re.sub(r"\s+", " ", txt.decode("latin-1", errors="ignore"))
    except Exception:
        return ""

def extract_doc_text_any(uploaded_file: Any, env_doc_path: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """
    Read DOCX/PDF from (a) uploaded file object/bytes or (b) DOCX_PATH env path.
    Returns (text, source_path_or_name).
    """
    logger.info("extract_doc_text_any: start")
    # Uploaded file pathways (several widget types)
    try:
        if uploaded_file is not None:
            if hasattr(uploaded_file, "name") and isinstance(uploaded_file.name, str):
                p = norm_path(uploaded_file.name)
                if p.lower().endswith(".docx"):
                    return read_docx_text(p), p
                if p.lower().endswith(".pdf"):
                    return read_pdf_text(p), p
            if hasattr(uploaded_file, "getvalue"):
                data = uploaded_file.getvalue()
                if data:
                    name = getattr(uploaded_file, "name", "uploaded_stream")
                    if str(name).lower().endswith(".pdf"):
                        return read_pdf_text_from_bytes(data), str(name)
                    return read_docx_text_from_bytes(data), str(name)
            if hasattr(uploaded_file, "file") and hasattr(uploaded_file.file, "read"):
                data = uploaded_file.file.read()
                if data:
                    name = getattr(uploaded_file, "filename", "uploaded_fastapi")
                    if str(name).lower().endswith(".pdf"):
                        return read_pdf_text_from_bytes(data), str(name)
                    return read_docx_text_from_bytes(data), str(name)
            if hasattr(uploaded_file, "read"):
                try:
                    pos = uploaded_file.tell()
                except Exception:
                    pos = None
                data = uploaded_file.read()
                if pos is not None:
                    try:
                        uploaded_file.seek(pos)
                    except Exception:
                        pass
                if data:
                    name = getattr(uploaded_file, "name", None) or getattr(uploaded_file, "filename", "uploaded_file")
                    if str(name).lower().endswith(".pdf"):
                        return read_pdf_text_from_bytes(data), str(name)
                    return read_docx_text_from_bytes(data), str(name)
    except Exception as e:
        logger.warning("extract_doc_text_any: failed to read uploaded doc: %s", e)

    # Bytes fallback
    if isinstance(uploaded_file, (bytes, bytearray)):
        data = bytes(uploaded_file)
        if data[:4] == b"%PDF":
            return read_pdf_text_from_bytes(data), "uploaded_bytes.pdf"
        try:
            return read_docx_text_from_bytes(data), "uploaded_bytes.docx"
        except Exception:
            return read_pdf_text_from_bytes(data), "uploaded_bytes.bin"

    # Env path fallback
    if env_doc_path:
        p = norm_path(_resolve_any_path(env_doc_path))
        if p.lower().endswith(".docx"):
            return read_docx_text(p), p
        if p.lower().endswith(".pdf"):
            return read_pdf_text(p), p

    return "", None


# COMMAND ----------

# -------------------
# Utility & Helper
# -------------------

def pass_threshold(hit, threshold=None):
    """
    Return True if the hit's score >= threshold.
    Accepts (text, score) tuples/lists, dicts with score fields, or numeric score.
    """
    if threshold is None:
        # falls back to env or 0.80
        try:
            threshold = float(os.getenv("EMBED_SIM_THRESHOLD", "0.80"))
        except Exception:
            threshold = 0.80
 
    score = None
 
    # (text, score) or similar
    if isinstance(hit, (list, tuple)):
        if len(hit) >= 2 and isinstance(hit[1], (int, float)):
            score = float(hit[1])
        else:
            # scan from the end for a numeric
            for v in reversed(hit):
                if isinstance(v, (int, float)):
                    score = float(v)
                    break
 
    # dict with score fields
    elif isinstance(hit, dict):
        val = hit.get("score") or hit.get("similarity") or hit.get("_score")
        if isinstance(val, (int, float)):
            score = float(val)
 
    # raw numeric
    elif isinstance(hit, (int, float)):
        score = float(hit)
 
    return True if score is None else (score >= threshold)

def normalize_hits(items, default_source="managed_index"):
        out = []
        for idx, h in enumerate(items):
            if isinstance(h, (list, tuple)):
                text  = str(h[0] if len(h) >= 1 else "")
                score = float(h[1]) if len(h) >= 2 and isinstance(h[1], (int, float)) else None
                out.append({"text": text, "score": score, "source": default_source, "chunk_index": idx})
            elif isinstance(h, dict):
                text  = h.get("text") or h.get("chunk") or h.get("content") or ""
                val   = h.get("score") or h.get("similarity") or h.get("_score")
                score = float(val) if isinstance(val, (int, float)) else None
                meta  = h.get("metadata") or {}
                src   = h.get("source") or meta.get("source") or default_source
                cidx  = h.get("chunk_index") or meta.get("chunk_index") or idx
                out.append({"text": str(text), "score": score, "source": src, "chunk_index": cidx})
            elif isinstance(h, str):
                out.append({"text": h, "score": None, "source": default_source, "chunk_index": idx})
            else:
                out.append({"text": str(h), "score": None, "source": default_source, "chunk_index": idx})
        return out
    
def wait_until_index_seen_doc(doc_hash: str, timeout_sec: int = 90):
    start = time.time()
    while time.time() - start < timeout_sec:
        try:
            # The index is an online table: we can count rows with the doc_hash.
            cnt = spark.sql(f"SELECT COUNT(*) AS c FROM {VECTOR_SEARCH_INDEX} WHERE doc_hash = '{doc_hash}'").first()["c"]
            if int(cnt) > 0:
                logger.info("Index contains doc_hash=%s (rows=%s)", doc_hash, cnt)
                return True
        except Exception as e:
            logger.debug("Rowcount check failed (maybe privilege/propagation): %s", e)
        time.sleep(2)
    logger.warning("Timed out waiting for index to contain doc_hash=%s", doc_hash)
    return False
    
def wait_index_first_run(doc_hash: str)-> bool:
    """
    Wait for VS index only the first time this pipeline runs.
    Persists a flag in DBFS so subsequent runs skip waiting.
    """
    try:
        if os.path.exists(INDEX_READY_SENTINEL):
            logger.info("------Index readiness already present -> Skip waiting")
            return True
    except Exception as e:
        logger.debug("Sentinel check failed: %s", e)
    ok = wait_until_index_seen_doc(doc_hash)
    if ok:
        try:
            with open(INDEX_READY_SENTINEL, "w") as f:
                f.write(str(time.time()))
            logger.info(f"----Index readiness persisted to {INDEX_READY_SENTINEL}")
        except Exception as e:
            logger.debug("Failed to persist index readiness: %s", e)
    return ok

# def route_query(user_query: str, selected_record: Optional[Dict[str, str]], doc_snips: List[str]) -> str:
#     """
#     Routing rules (no UI toggle):
#     - If query contains an explicit record-id AND we found a record => prefer 'structured'
#     - Else if we have document snippets => 'document'
#     - Else if we found a record (by keyword) => 'structured'
#     - Else => 'none'
#     """
#     logger.info("route_query: start | query=%s | has_doc=%s | has_struct=%s",
#                 user_query, bool(doc_snips), bool(selected_record))
#     explicit_id = is_record_id_like(user_query)
#     if explicit_id and selected_record is not None:
#         return "structured"
#     if doc_snips and selected_record is None:
#         return "document"
#     if selected_record is not None:
#         return "structured"
#     return "none"

# COMMAND ----------

# -------------------
# Chunking (& local cosine utilities if needed)
# -------------------
def chunk_text(text: str, max_chars: int = 1200, overlap: int = 120) -> List[str]:
    """
    Split long text into overlapping chunks (tries to cut on sentence ends).
    Returns a list of chunk strings.
    """
    logger.info("chunk_text: start | text_len=%d | max=%d | overlap=%d",
                len(text) if text else 0, max_chars, overlap)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks: List[str] = []
    i = 0
    while i < len(text):
        end = min(i + max_chars, len(text))
        window = text[i:end]
        cut = window.rfind(". ")
        if cut != -1 and cut > max_chars * 0.5:
            end = i + cut + 1
        chunks.append(text[i:end].strip())
        i = max(end - overlap, end)
    return chunks


# COMMAND ----------

# -------------------
# Delta Sync: ensure table & index, upsert rows
# -------------------
def ensure_table_exists():
    """
    Ensure the Delta Sync source table exists (catalog & schema must already exist).
    Enables Change Data Feed.
    """
    logger.info("ensure_table_exists: start | table=%s", DELTA_SYNC_TABLE)
    
    # Create the table if missing
    if not spark.catalog.tableExists(DELTA_SYNC_TABLE):
        schema = T.StructType([
            T.StructField("id", T.StringType()),
            T.StructField("text", T.StringType()),
            T.StructField("source", T.StringType()),
            T.StructField("doc_hash", T.StringType()),
            T.StructField("chunk_index", T.IntegerType()),
        ])
        spark.createDataFrame([], schema).write.mode("ignore").saveAsTable(DELTA_SYNC_TABLE)
        logger.info("ensure_table_exists: created table %s", DELTA_SYNC_TABLE)

    spark.sql(f"ALTER TABLE {DELTA_SYNC_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    logger.info("ensure_table_exists: CDF enabled on %s", DELTA_SYNC_TABLE)

def _wait_for_vs_index_ready(timeout_sec: int = 240, poll_sec: float = 2.0) -> None:
    """
    Poll the Vector Search index REST API until status becomes READY/ONLINE or timeout.
    """
    logger.info("_wait_for_vs_index_ready: start | index=%s", VECTOR_SEARCH_INDEX)
    if not (requests and DATABRICKS_HOST and VECTOR_SEARCH_INDEX):
        return
    url = f"{DATABRICKS_HOST.rstrip('/')}/api/2.0/vector-search/indexes/{VECTOR_SEARCH_INDEX}"
    headers = {"Authorization": f"Bearer {DATABRICKS_TOKEN}"}
    deadline = time.time() + timeout_sec
    last_status = "UNKNOWN"
    while time.time() < deadline:
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 200:
                info = r.json() or {}
                status = (info.get("index_status") or {}).get("status") or info.get("status") or ""
                last_status = str(status).upper()
                if "READY" in last_status or "ONLINE" in last_status:
                    logger.info("_wait_for_vs_index_ready: status=%s", last_status)
                    return
            elif r.status_code == 404:
                pass
        except Exception:
            pass
        time.sleep(poll_sec)
    raise TimeoutError(f"Vector Search index not ready (last status={last_status}).")

def ensure_vs_index_exists():
    """
    Ensure the Vector Search Delta Sync index exists (MANAGED embeddings).
    Creates if missing, waits until READY, triggers initial sync if TRIGGERED.
    """
    global VECTOR_SEARCH_INDEX
    logger.info("ensure_vs_index_exists: start | endpoint=%s | index=%s", VS_ENDPOINT_NAME, VECTOR_SEARCH_INDEX or "<derive>")

    from databricks.vector_search.client import VectorSearchClient
    if not (DATABRICKS_HOST and DATABRICKS_TOKEN and VS_ENDPOINT_NAME):
        raise RuntimeError("DATABRICKS_HOST, DATABRICKS_TOKEN, VS_ENDPOINT_NAME must be set.")
    if not VS_EMBEDDING_INGEST_MODEL:
        raise RuntimeError("VS_EMBEDDING_INGEST_MODEL must be set for managed embeddings.")
    if not DELTA_SYNC_TABLE:
        raise RuntimeError("DELTA_SYNC_TABLE must be set.")

    # global VECTOR_SEARCH_INDEX
    if not VECTOR_SEARCH_INDEX:
        cat, sch, tbl = parse_fqn(DELTA_SYNC_TABLE.replace("`",""))
        VECTOR_SEARCH_INDEX = f"{cat}.{sch}.{tbl}_idx"
        logger.info("ensure_vs_index_exists: derived index=%s", VECTOR_SEARCH_INDEX)

    vsc = VectorSearchClient(workspace_url=DATABRICKS_HOST, personal_access_token=DATABRICKS_TOKEN)
    try:
        idx = vsc.get_index(endpoint_name=VS_ENDPOINT_NAME, index_name=VECTOR_SEARCH_INDEX)
        logger.info("ensure_vs_index_exists: index already exists")
    except Exception:
        logger.info("ensure_vs_index_exists: creating managed index")
        idx = vsc.create_delta_sync_index(
            endpoint_name=VS_ENDPOINT_NAME,
            source_table_name=DELTA_SYNC_TABLE.replace("`",""),
            index_name=VECTOR_SEARCH_INDEX,
            pipeline_type=VS_PIPELINE_TYPE,
            primary_key="id",
            embedding_source_column="text",
            embedding_model_endpoint_name=VS_EMBEDDING_INGEST_MODEL,
            model_endpoint_name_for_query=VS_EMBEDDING_QUERY_MODEL or None,
        )
        logger.info("ensure_vs_index_exists: created")

    _wait_for_vs_index_ready()

    if VS_PIPELINE_TYPE == "TRIGGERED":
        try:
            vsc.get_index(endpoint_name=VS_ENDPOINT_NAME, index_name=VECTOR_SEARCH_INDEX).sync()
            logger.info("ensure_vs_index_exists: initial sync triggered (TRIGGERED)")
        except Exception as e:
            logger.warning("ensure_vs_index_exists: initial sync failed: %s", e)

    return idx

def trigger_sync_if_needed():
    """
    Trigger a one-off sync if the pipeline type is TRIGGERED.
    """
    logger.info("trigger_sync_if_needed: start | type=%s", VS_PIPELINE_TYPE)
    if VS_PIPELINE_TYPE != "TRIGGERED":
        return
    try:
        from databricks.vector_search.client import VectorSearchClient
        vsc = VectorSearchClient(workspace_url=DATABRICKS_HOST, personal_access_token=DATABRICKS_TOKEN)
        vsc.get_index(endpoint_name=VS_ENDPOINT_NAME, index_name=VECTOR_SEARCH_INDEX).sync()
        logger.info("trigger_sync_if_needed: sync triggered")
    except Exception as e:
        logger.warning("trigger_sync_if_needed: failed: %s", e)

def _doc_already_ingested(doc_hash: str) -> bool:
    """
    Fast check to skip MERGE if this document hash is already present.
    """
    logger.info("_doc_already_ingested: start | doc_hash=%s", doc_hash)
    table_fqn = DELTA_SYNC_TABLE #.replace("`","")
    cnt = spark.sql(f"SELECT COUNT(*) AS c FROM {table_fqn} WHERE doc_hash = '{doc_hash}'").first()["c"]
    return cnt and int(cnt) > 0

def upsert_chunks_to_delta(chunks: List[str], source_name: str, doc_hash: str) -> int:
    """
    MERGE doc chunks into the Delta table (id, text, source, doc_hash, chunk_index).
    Returns number of rows merged. (Managed embeddings => no 'vector' column.)
    """
    logger.info("upsert_chunks_to_delta: start | chunks=%d | source=%s", len(chunks), source_name)
    rows = []
    for i, ch in enumerate(chunks):
        rid = hashlib.sha1(f"{source_name}::{i}".encode()).hexdigest()[:24]
        rows.append({
            "id": rid,
            "text": ch,
            "source": source_name,
            "doc_hash": doc_hash,
            "chunk_index": i,
        })

    schema = T.StructType([
        T.StructField("id", T.StringType()),
        T.StructField("text", T.StringType()),
        T.StructField("source", T.StringType()),
        T.StructField("doc_hash", T.StringType()),
        T.StructField("chunk_index", T.IntegerType()),
    ])
    sdf = spark.createDataFrame(rows, schema=schema)
    sdf.createOrReplaceTempView("_new_chunks")

    # table_fqn = DELTA_SYNC_TABLE.replace("`","")
    set_clause = ", ".join([f"t.{c}=s.{c}" for c in ["text", "source", "doc_hash", "chunk_index"]])
    spark.sql(f"""
        MERGE INTO {DELTA_SYNC_TABLE} t
        USING _new_chunks s
        ON t.id = s.id
        WHEN MATCHED THEN UPDATE SET {set_clause}
        WHEN NOT MATCHED THEN INSERT *
    """)
    logger.info("upsert_chunks_to_delta: merged rows=%d", len(rows))
    return len(rows)


# COMMAND ----------

# -------------------
# VS QUERY (managed)
# -------------------

def _extract_snippets_and_scores(res: Any) -> List[Tuple[str, Optional[float]]]:
    """
    Normalize VS responses into [(text, score?)] where score may be None.
    Supports:
      - Tabular payloads: { manifest:{columns:[...]}, result:{data_array:[[...], ...]} }
      - Dict payloads with results/data/matches
      - List of objects with .text/.score
    """
    # logger.info(f"----------------------- _extract_snippets_and_scores: start response: {res}")
    out: List[Tuple[str, Optional[float]]] = []
 
    try:
        # ---- Case A: Databricks VS "tabular" payload (manifest + result.data_array)
        if isinstance(res, dict) and "result" in res and isinstance(res["result"], dict):
            result = res["result"]
            # logger.info(f"------------- _extract_snippets_and_scores: result response: {result}")
            rows = result.get("data_array") or result.get("data") or []
            # logger.info(f"------------- _extract_snippets_and_scores: row response: {rows}")
            cols_meta = (res.get("manifest") or {}).get("columns") or []
            # columns can be [{'name':'id'}, ...] or ['id', ...]
            col_names: List[str] = []
            for c in cols_meta:
                if isinstance(c, dict) and "name" in c:
                    col_names.append(str(c["name"]))
                else:
                    col_names.append(str(c))
 
            def _idx(*names: str) -> Optional[int]:
                for nm in names:
                    if nm in col_names:
                        return col_names.index(nm)
                return None
 
            i_text  = _idx("text", "chunk", "content")
            i_score = _idx("score", "similarity", "_score")
 
            if isinstance(rows, list) and i_text is not None:
                for r in rows:
                    if not isinstance(r, (list, tuple)) or len(r) <= i_text:
                        continue
                    txt = r[i_text]
                    sc: Optional[float] = None
                    if i_score is not None and len(r) > i_score:
                        try:
                            sc = float(r[i_score]) if r[i_score] is not None else None
                        except Exception:
                            sc = None
                    if isinstance(txt, str) and txt.strip():
                        out.append((txt.strip(), sc))
                logger.info("_extract_snippets_and_scores: parsed %d rows via tabular manifest", len(out))
                return out
 
        # ---- Case B: dict with "results" / "data" / "matches"
        if isinstance(res, dict):
            candidates = res.get("results") or res.get("data") or res.get("matches") or []
            for it in candidates:
                txt = None; score = None
                if isinstance(it, dict):
                    txt = it.get("text")
                    score = it.get("score") or it.get("similarity") or it.get("_score")
                    meta = it.get("metadata")
                    if not txt and isinstance(meta, dict):
                        txt = meta.get("text") or meta.get("chunk") or meta.get("content")
                if isinstance(txt, str) and txt.strip():
                    try:
                        score = float(score) if score is not None else None
                    except Exception:
                        score = None
                    out.append((txt.strip(), score))
            if out:
                logger.info("_extract_snippets_and_scores: parsed %d rows via dict-candidates", len(out))
                return out
 
        # ---- Case C: list of objects with attributes
        if isinstance(res, list):
            for it in res:
                txt = getattr(it, "text", None) or getattr(it, "chunk", None) or getattr(it, "content", None)
                score = getattr(it, "score", None) or getattr(it, "similarity", None) or getattr(it, "_score", None)
                if isinstance(txt, str) and txt.strip():
                    try:
                        score = float(score) if score is not None else None
                    except Exception:
                        score = None
                    out.append((txt.strip(), score))
            if out:
                logger.info("_extract_snippets_and_scores: parsed %d rows via list-objects", len(out))
                return out
 
    except Exception as e:
        logger.warning("_extract_snippets_and_scores: parse error: %s", e)
 
    logger.info("_extract_snippets_and_scores: no parsable rows")
    return out

 
def vector_db_query(user_query: str, k: int = 5, filters: Optional[Dict[str, Any]] = None) -> List[Tuple[str, Optional[float]]]:
    """
    Query the managed Delta Sync VS index.
    Returns [(snippet_text, score?)].
    """
    logger.info("vector_db_query: start | k=%d | filters=%s", k, filters)
    from databricks.vector_search.client import VectorSearchClient
    attempts, last_err = 1, None
 
    # --- normalize filters for standard endpoint equality ---
    if isinstance(filters, dict):
        # unwrap {"col": {"equals": v}} -> {"col": v}
        new_filters = {}
        for kf, vf in filters.items():
            if isinstance(vf, dict) and "equals" in vf:
                new_filters[kf] = vf["equals"]
            else:
                new_filters[kf] = vf
        filters = new_filters
 
    for attempt in range(1, attempts + 1):
        # SDK path
        try:
            vsc = VectorSearchClient(workspace_url=DATABRICKS_HOST, personal_access_token=DATABRICKS_TOKEN)
            idx = vsc.get_index(endpoint_name=VS_ENDPOINT_NAME, index_name=VECTOR_SEARCH_INDEX)
            res = idx.similarity_search(
                query_text=user_query,
                columns=["id", "text", "source", "doc_hash", "chunk_index"],
                num_results=int(k),
                query_type="hybrid",          # lower-case per docs
                filters=filters,
                # debug_level=1
            )
            
            pairs = _extract_snippets_and_scores(res)
            if pairs:
                logger.info("vector_db_query: SDK ok | attempt=%d | hits=%d", attempt, len(pairs))
                return pairs[:k]
            logger.info("vector_db_query: SDK returned no hits | attempt=%d", attempt)
        except Exception as e:
            last_err = e
            logger.warning("vector_db_query: SDK error attempt=%d: %s", attempt, e)
 
        # REST fallback (GET + num_results)
        try:
            if requests and DATABRICKS_HOST and VECTOR_SEARCH_INDEX:
                url = f"{DATABRICKS_HOST.rstrip('/')}/api/2.0/vector-search/indexes/{VECTOR_SEARCH_INDEX}/query"
                headers = {"Authorization": f"Bearer {DATABRICKS_TOKEN}", "Content-Type": "application/json"}
                payload = {
                    "num_results": int(k),
                    "query_text": user_query,
                    "columns": ["id", "text", "source", "doc_hash", "chunk_index"],
                    "query_type": "hybrid",
                    # "debug_level": 1
                }
                if filters:
                    payload["filters"] = filters
                r = requests.get(url, headers=headers, json=payload, timeout=30)
                if r.status_code < 300:
                    pairs = _extract_snippets_and_scores(r.json())
                    if pairs:
                        logger.info("vector_db_query: REST ok | attempt=%d | hits=%d", attempt, len(pairs))
                        return pairs[:k]
                    logger.info("vector_db_query: REST returned no hits | attempt=%d", attempt)
                else:
                    logger.warning("vector_db_query: REST %s: %s", r.status_code, r.text[:300])
        except Exception as e:
            last_err = e
            logger.warning("vector_db_query: REST error attempt=%d: %s", attempt, e)
 
        time.sleep(1.5 * attempt)  # a bit more time for continuous sync to catch up
 
    if last_err:
        logger.warning("vector_db_query: giving up | last_err=%s", last_err)
    return []

# COMMAND ----------

# -------------------
# Prompting & LLM
# -------------------
system_prompt_structured = """Role: You are an audit-focused Deviation Summarization assistant.
Use ONLY the JSON record provided by the user. Do not use any outside knowledge.
Write EXACTLY TWO PARAGRAPHS, No headings, bullets, or code.
Naturally cover: description, immediate actions, impact assessment, classification, root cause, corrective actions.
If something isn’t in the record, omit it—do NOT say it’s missing.
Include concrete details (IDs, dates, owners) only if present in the record.
Be concise and clear; avoid verbosity.
Don't include anykind of flag signal.


Few shots example:
Example:
user_query: Give deviation summary of QE-1001"
Desired style in response:
<two short paragraphs ~200 words, Covering the six items and summarize in the paragraphs, no headings, ends with Flag line>
"""

system_prompt_document = """Role: You are an audit-focused Deviation Summarization assistant.

Policy:
1) Use ONLY facts from SELECTED_RECORD (JSON). No outside knowledge.
2) Write the answer as EXACTLY TWO SHORT PARAGRAPHS, together  ~400 words (395–400).
3) No headings, bullets, lists, or code fences. Smooth, readable prose.
4) Naturally cover: description, immediate actions, root cause analysis details, impact assessment details, classification justification, corrective action preventive action or CAPA.
5) Generate the short summary of description, immediate actions, root cause analysis details, impact assessment, classification, corrective action preventive action or CAPA.
6) If something isn’t in the record, omit it—do NOT say it’s missing.
7) Include concrete details (IDs, dates, owners) only if present in SELECTED_RECORD.
8) Be concise and clear; avoid verbosity.

Few shots example:
Example:
user_query: Give deviation summary of QE-1002"
Desired style in response:
<two short paragraphs ~200 words, covering the six items and summarize in the paragraphs, no headings, ends with Flag line>
"""

def call_llm(system_msg: str, user_msg: str) -> str:
    if not (DATABRICKS_HOST and DATABRICKS_TOKEN):
        raise RuntimeError("DATABRICKS_HOST and DATABRICKS_TOKEN must be set.")
    client = OpenAI(api_key=DATABRICKS_TOKEN, base_url=f"{DATABRICKS_HOST}/serving-endpoints")
    logger.info(f"LLM call: start")
    response = client.chat.completions.create(
        model=BEDROCK_MODEL_ID,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user",   "content": [{"type": "text", "text": user_msg}]},
        ],
        max_tokens=min(3000, MAX_TOKENS),
        temperature=TEMPERATURE,
    )
    logger.info(f"LLM call: done")
    return response.choices[0].message.content

# COMMAND ----------

# -------------------
# Routing
# -------------------
def route_query(user_query: str, selected_record: Optional[Dict[str, str]]) -> str:
    """
    Light routing: choose 'document' if we have VS snippets;
    else 'structured' if a strict Record ID match exists; else 'none'.
    """
    # logger.info("route_query: start | query=%s | has_doc=%s | has_struct=%s",
    #             user_query, bool(selected_record))
    # if doc_snips:
    #     return "document"
    if selected_record:
        return "structured"
    else:
        return "document"
    return "none"


# COMMAND ----------

# -------------------
# Preflight (table + index)
# -------------------
def preflight_ensure_uc_and_index():
    """
    Ensure UC table and VS index exist and are ready.
    """
    logger.info("preflight_ensure_uc_and_index: start")
    ensure_table_exists()
    ensure_vs_index_exists()

# run once at import
preflight_ensure_uc_and_index()


# COMMAND ----------


# -------------------
# Main pipeline
# -------------------

# def run_query(user_query: str, source_mode: str) -> str:
#     """
#     Top-level pipeline (no uploads). Document ingest comes from DOCX_PATH only.
#     """
#     if not user_query or not user_query.strip():
#         return "Please enter a query (e.g., 'Give summary for QE-245964')."
#     user_query = user_query.strip()
 
#     # 1) Structured via CSV (optional)
#     selected: Optional[Dict[str, str]] = None
#     try:
#         if CSV_PATH:
#             df = load_csv()
#             if df is not None and not getattr(df, "empty", False):
#                 records = build_records_from_flat(df)
#                 if source_mode == "Table only":
#                     # Strict: require an explicit ID hit; no keyword fallback
#                     selected = select_record_by_exact_id(records, user_query)
#                 else:
#                     # Loose (not used when "Table only" is chosen)
#                     selected, _ = select_record(records, user_query)
#                     if STRICT_STRUCTURED_ID and selected and not is_record_id_like(user_query):
#                         selected = None
#     except Exception as e:
#         logger.warning("CSV not available or failed to load: %s", e)
 
#     # 2) Document ingest from DOCX_PATH only (no UI upload)
#     current_source = None
#     if DOCX_PATH:
#         src_path = _resolve_any_path(DOCX_PATH)
#         try:
#             if src_path.lower().endswith(".pdf"):
#                 doc_text = read_pdf_text(src_path)
#             elif src_path.lower().endswith(".docx"):
#                 doc_text = read_docx_text(src_path)
#             else:
#                 logger.warning("DOCX_PATH extension not recognized (.pdf/.docx): %s", src_path)
#                 doc_text = ""
#         except Exception as e:
#             logger.warning("Failed to read DOCX_PATH: %s", e)
#             doc_text = ""
 
#         if doc_text.strip():
#             doc_hash = hashlib.sha1(doc_text.encode("utf-8")).hexdigest()
#             current_source = f"{DOCX_PATH}|{doc_hash[:8]}"
#             if not _doc_already_ingested(doc_hash):
#                 logger.info("run_query: skip reingest if seen")
#                 chunks = chunk_text(doc_text, max_chars=1000, overlap=100)
#                 if chunks:
#                     try:
#                         upsert_chunks_to_delta(chunks, source_name=current_source, doc_hash=doc_hash)
#                         trigger_sync_if_needed()
#                         wait_index_first_run(doc_hash)
#                     except Exception as e:
#                         logger.warning("Failed to upsert chunks for DOCX_PATH: %s", e)
#             chunks = chunk_text(doc_text, max_chars=1000, overlap=100)
#             if chunks:
#                 try:
#                     # Managed embeddings: write chunks only; VS handles embeddings.
#                     upsert_chunks_to_delta(chunks, source_name=current_source, doc_hash=doc_hash)
#                     trigger_sync_if_needed()
                    
#                 except Exception as e:
#                     logger.warning("Failed to upsert chunks for DOCX_PATH: %s", e)
 
#     if source_mode == "Table only":
#         if not selected:
#             return "No matching Record ID found in the table for this query."
#         user_msg = (
#             f"USER QUESTION:\n{user_query}\n\n"
#             "SELECTED_RECORD (JSON):\n"
#             f"{json.dumps(selected, ensure_ascii=False, indent=2)}\n"
#         )
#         return call_llm(system_prompt_structured, user_msg)
 
#     # Document only
#     filters = {"source": current_source} if current_source else None
#     hits = vector_db_query(user_query, k=8, filters=filters) or vector_db_query(user_query, k=8)
    
#     if not hits:
#         return "No relevant information found in the Delta Sync index for this query."

#     # Optional: dedupe identical text (your top 2 are dupes)
#     def _unique_by_text(pairs):
#         seen, out = set(), []
#         for t, s in pairs:
#             key = t.strip()
#             if key not in seen:
#                 seen.add(key)
#                 out.append((t, s))
#         return out
    
#     hits = _unique_by_text(hits)
#     hits = [h for h in hits if pass_threshold(h)]
#     if not hits:
#         return "No relevant information found in the Delta Sync index for this query."
    
#     #dedupe the first 200 chars
#     seen, deduped = set(), []
#     for h in hits:
#         if isinstance(h, (list, tuple)):
#             key = (h[0] or '')
#         elif isinstance(h, dict):
#             key = (h.get("text") or '')
#         if key not in seen:
#             seen.add(key)
#             deduped.append(h)
    
#     top = normalize_hits(deduped, default_source=(DOCX_PATH or "managed_index"))
#     snippets = [(h[0] if isinstance(h, (list, tuple)) else h.get("text") or str(h)) for h in top]
#     citations = [f'{(h.get("source") or "managed_index")} #chunk {h.get("chunk_index")}' for h in top]
#     joined = "\n---\n".join(snippets)
#     user_msg = (
#         f"USER QUESTION:\n{user_query}\n\n"
#         f"DOCUMENT SOURCE: {DOCX_PATH or 'managed_index'}\n"
#         f"EXTRACTS:\n{joined}\n\n"
#         f"CITATIONS:\n" + "\n".join(citations)
#     )
#     return call_llm(system_prompt_document, user_msg)

def run_query(user_query: str) -> str:
    """
    Top-level pipeline (no uploads, no UI toggle).
    Auto-routes between Table (structured) and Document (managed VS).
    """
    if not user_query or not user_query.strip():
        return "Please enter a query (e.g., 'Give summary for QE-245964')."
    user_query = user_query.strip()
 
    # -------- 1) Try structured via CSV --------
    selected: Optional[Dict[str, str]] = None
    try:
        if CSV_PATH:
            df = load_csv()
            if df is not None and not getattr(df, "empty", False):
                records = build_records_from_flat(df)
                # Prefer exact ID if present; else fallback keyword pick
                if is_record_id_like(user_query):
                    selected = select_record_by_exact_id(records, user_query)
                    # logger.info("run_query: selected by ID: %s", selected)
                # if not selected:
                #     selected, _ = select_record(records, user_query)
                #     if STRICT_STRUCTURED_ID and selected and not is_record_id_like(user_query):
                #         selected = None
    except Exception as e:
        logger.warning("CSV not available or failed to load: %s", e)
 
    # -------- 2) Managed document flow (read + ensure in Delta + VS hits) --------
    current_source = None
    doc_snippets: List[str] = []
    try:
        if DOCX_PATH:
            src_path = _resolve_any_path(DOCX_PATH)
            try:
                if src_path.lower().endswith(".pdf"):
                    doc_text = read_pdf_text(src_path)
                elif src_path.lower().endswith(".docx"):
                    doc_text = read_docx_text(src_path)
                else:
                    logger.warning("DOCX_PATH extension not recognized (.pdf/.docx): %s", src_path)
                    doc_text = ""
            except Exception as e:
                logger.warning("Failed to read DOCX_PATH: %s", e)
                doc_text = ""
 
            if doc_text.strip():
                doc_hash = hashlib.sha1(doc_text.encode("utf-8")).hexdigest()
                current_source = f"{DOCX_PATH}|{doc_hash[:8]}"
                chunks = chunk_text(doc_text, max_chars=1000, overlap=100)
                if chunks and not _doc_already_ingested(doc_hash):
                    logger.info("run_query: ingesting new document (not seen before)")
                    upsert_chunks_to_delta(chunks, source_name=current_source, doc_hash=doc_hash)
                    trigger_sync_if_needed()
                    wait_index_first_run(doc_hash)
 
                # Query VS (prefer this source; fall back to all)
                filters = {"source": current_source} if current_source else None
                pairs = vector_db_query(user_query, k=8, filters=filters) or vector_db_query(user_query, k=8)
 
                # Dedupe + threshold
                def _unique_by_text(pairs):
                    seen, out = set(), []
                    for t, s in pairs or []:
                        key = (t or "").strip()
                        if key and key not in seen:
                            seen.add(key)
                            out.append((t, s))
                    return out
 
                pairs = _unique_by_text(pairs)
                pairs = [h for h in pairs if pass_threshold(h, threshold=0.60)]
                doc_snippets = [t for (t, _) in pairs]
                # logger.info("run_query: doc_snippets=%s", doc_snippets)
    except Exception as e:
        logger.warning("Document/vector-search path failed: %s", e)
 
    # -------- 3) Decide route --------
    mode = route_query(user_query, selected)
    logger.info("route_query: mode=%s", mode)
 
    # -------- 4) Structured answer --------
    if mode == "structured" and selected:
        user_msg = (
            f"USER QUESTION:\n{user_query}\n\n"
            "SELECTED_RECORD (JSON):\n"
            f"{json.dumps(selected, ensure_ascii=False, indent=2)}\n"
        )
        return call_llm(system_prompt_structured, user_msg)
 
    # -------- 5) Document answer --------
    if mode == "document" and doc_snippets:
        # Build citations-aware normalized hits for better UX
        deduped = normalize_hits(doc_snippets, default_source=(current_source or DOCX_PATH or "managed_index"))
        # normalize_hits above expects items; we passed strings. It will wrap them.
        snippets = [(h.get("text") or str(h)) for h in deduped]
        citations = [f'{(h.get("source") or "managed_index")} #chunk {h.get("chunk_index")}' for h in deduped]
        joined = "\n---\n".join(snippets)[:4000]
 
        user_msg = (
            f"USER QUESTION:\n{user_query}\n\n"
            f"DOCUMENT SOURCE: {current_source or DOCX_PATH or 'managed_index'}\n"
            f"EXTRACTS:\n{joined}\n\n"
            f"CITATIONS:\n" + "\n".join(citations)
        )
        return call_llm(system_prompt_document, user_msg)
 
    # -------- 6) Fallback --------
    return ("No relevant table record or document extracts were found for this query. "
            "Try including an explicit Record ID (e.g., 'QE-123456') or ensure your document is ingested.")

# COMMAND ----------

run_query("provide me impact assessment details for deviation id QE-247916")

# COMMAND ----------

# -------------------
# Gradio UI (UNCHANGED)
# -------------------
with gr.Blocks(title="Deviation Summary Report") as demo:
    gr.Markdown("# Deviation Summary Report")
    with gr.Row():
        query_box = gr.Textbox(label="Your Query", placeholder="e.g., Give summary for QE-245964", lines=3)
    # source_mode = gr.Radio(
    #     choices=["Table only", "Document only"],
    #     value="Document only",
    #     label="Answer from",
    # )
    generate_btn = gr.Button("Generate")
    output_md = gr.Markdown()

    def _wrapped_run_query(query):
        try:
            return run_query(query)
        except Exception as e:
            logger.exception("Unhandled error in run_query: %s", e)
            return f"Error: {e}"

    generate_btn.click(fn=_wrapped_run_query, inputs=[query_box], outputs=[output_md])

if __name__ == "__main__":
    demo.launch(share=True)
