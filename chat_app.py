from flask import Blueprint, request, Response, jsonify
from flask_cors import CORS
import json, logging, traceback
from datetime import datetime
import sqlite3, os
from dotenv import load_dotenv

from sql_guard import guarded_select
from llm_logic import LlmOrchestrator
from schema_context import get_schema_context

# -------- RAG Imports --------
import weaviate
import ollama
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

chat_bp = Blueprint("chat", __name__)
CORS(chat_bp)

DB_PATH = "chat_history.db"
import sys
log = logging.getLogger("chat")

# ensure chat logger uses same stdout handler as main
if not log.handlers:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s")
    handler.setFormatter(formatter)
    log.addHandler(handler)

log.setLevel(logging.INFO)
log.propagate = True


load_dotenv()
MODEL = os.getenv("MODEL")

# -------- RAG Config --------
WEAVIATE_URL = "http://localhost:8080"
PDF_PATH = "./files/bank_financials.pdf"
EMBED_MODEL = "nomic-embed-text"
CLASS_NAME = "PDFDocument"

# Global Weaviate client
weaviate_client = None
pdf_ingested = False

def init_weaviate():
    """Initialize Weaviate client and ingest PDF if needed."""
    global weaviate_client, pdf_ingested
    try:
        weaviate_client = weaviate.Client(WEAVIATE_URL)
        log.info("✅ Weaviate client connected")
        
        # Check if PDF already ingested
        result = weaviate_client.data_object.get_list(class_name=CLASS_NAME, limit=1)
        if result and len(result.get("objects", [])) > 0:
            log.info("✅ PDF already ingested into Weaviate")
            pdf_ingested = True
            return
        
        # Load and ingest PDF
        if not os.path.exists(PDF_PATH):
            log.warning(f"⚠️ PDF not found at {PDF_PATH}")
            return
        
        log.info("📄 Loading PDF and chunking...")
        reader = PdfReader(PDF_PATH)
        full_text = ""
        for page in reader.pages:
            full_text += page.extract_text() or ""
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )
        chunks = text_splitter.split_text(full_text)
        
        log.info(f"📤 Ingesting {len(chunks)} chunks into Weaviate...")
        for i, chunk in enumerate(chunks):
            vector = ollama.embeddings(
                model=EMBED_MODEL,
                prompt=chunk
            )["embedding"]
            
            weaviate_client.data_object.create(
                data_object={
                    "text": chunk,
                    "source": PDF_PATH
                },
                vector=vector,
                class_name=CLASS_NAME
            )
            if (i + 1) % 10 == 0:
                log.info(f"  Ingested {i + 1}/{len(chunks)} chunks...")
        
        pdf_ingested = True
        log.info("✅ PDF successfully embedded and ingested into Weaviate")
    
    except Exception as e:
        log.error(f"❌ Weaviate initialization failed: {e}")
        weaviate_client = None
        pdf_ingested = False


def search_pdf_semantic(query: str, top_k: int = 3) -> list:
    """Search Weaviate for relevant PDF chunks using semantic search."""
    if not weaviate_client or not pdf_ingested:
        return []
    
    try:
        # Embed the query
        query_vector = ollama.embeddings(
            model=EMBED_MODEL,
            prompt=query
        )["embedding"]
        
        # Search in Weaviate
        result = weaviate_client.query.get(CLASS_NAME, ["text", "source"]) \
            .with_near_vector({"vector": query_vector}) \
            .with_limit(top_k) \
            .do()
        
        chunks = []
        if result.get("data", {}).get("Get", {}).get(CLASS_NAME):
            for obj in result["data"]["Get"][CLASS_NAME]:
                chunks.append(obj.get("text", ""))
        
        return chunks
    except Exception as e:
        log.warning(f"⚠️ PDF semantic search failed: {e}")
        return []


# ---------- Utility DB ops ----------
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def save_message(session_id, role, content):
    conn = get_db(); cur = conn.cursor()
    cur.execute(
        "INSERT INTO messages (session_id, role, content, created_at) VALUES (?,?,?,?)",
        (session_id, role, content, datetime.now().isoformat())
    )
    conn.commit(); conn.close()

def create_session():
    conn = get_db(); cur = conn.cursor()
    cur.execute("INSERT INTO sessions (created_at) VALUES (?)", (datetime.now().isoformat(),))
    sid = cur.lastrowid
    conn.commit(); conn.close()
    return sid


# ---------- Orchestrator ----------
ORCH = LlmOrchestrator(
    sql_model=MODEL,
    answer_model=MODEL,
    sql_temperature=0.1,
    answer_temperature=0.3,
    num_ctx=8192,
)


# ---------- SSE Chat ----------
@chat_bp.route("/stream")
def stream_chat():
    msg = (request.args.get("message") or "").strip()
    sid = request.args.get("session_id", type=int) or create_session()
    save_message(sid, "user", msg)

    def sse(data: str):
        return f"data: {json.dumps({'token': data, 'session_id': sid})}\n\n"

    def generate():
        yield sse("💭 Checking for PDF context...")
        
        # Try semantic search on PDF first
        pdf_chunks = search_pdf_semantic(msg, top_k=3)
        
        if pdf_chunks:
            yield sse("📄 Found relevant PDF content, generating answer...")
            try:
                llm = ChatOpenAI(model=MODEL, temperature=0.3)
                
                context_text = "\n\n".join([f"[PDF Chunk]\n{chunk}" for chunk in pdf_chunks])
                
                prompt = ChatPromptTemplate.from_template("""
You are a helpful banking analyst. Based on the following PDF context from bank financials, answer the user's question.

PDF Context:
{context}

User Question: {question}

Provide a clear, concise answer based on the PDF content. If the information is not in the PDF, say so.
                """)
                
                chain = prompt | llm
                response = chain.invoke({
                    "context": context_text,
                    "question": msg
                })
                
                answer = response.content if hasattr(response, 'content') else str(response)
                yield sse(f"{answer}")
                save_message(sid, "assistant", answer)
                yield "data: [DONE]\n\n"
                return
                
            except Exception as e:
                log.warning(f"PDF answer generation failed: {e}, falling back to SQL...")
                yield sse(f"⚠️ {e}\n💭 Falling back to SQL mode...")
        
        yield sse("💭 Generating SQL...")
        try:
            ctx = get_schema_context()
            schema_text = ctx["schema_text"]
            context = {
                "enums": ctx["enums"],
                "descriptions": ctx["descriptions"]
            }

            sql, err = ORCH.generate_sql_with_retries(
                session_id=sid,
                question=msg,
                schema_text=schema_text,
                context_obj=context,
                validate_fn=lambda q: validator_explain_and_dryrun(q),
                trace_fn=lambda s, p, r, e: log.info("[%s] %s", s, e or r)
            )

            if err:
                yield sse(f"❌ SQL generation failed: {err}")
                yield "data: [DONE]\n\n"
                save_message(sid, "assistant", f"SQL generation failed: {err}")
                return

            yield sse(f"🧪 Running SQL...\n\n```sql\n{sql}\n```")
            conn = get_db()
            rows, final_sql, exec_err = guarded_select(sql, [], conn, max_repair_loops=1, planner_callback=None)
            conn.close()

            if exec_err:
                yield sse(f"❌ SQL failed: {exec_err}")
                yield "data: [DONE]\n\n"
                save_message(sid, "assistant", f"SQL failed: {exec_err}")
                return

            yield sse("🧾 Drafting answer...")
            answer = ORCH.generate_answer_from_rows(
                session_id=sid,
                question=msg,
                sql_used=final_sql,
                rows=rows or [],
                trace_fn=lambda s, p, r, e: log.info("[%s] %s", s, e or r)
            )

            log.info(f"Final SQL: {final_sql}")
            yield sse(f"{answer}")
            save_message(sid, "assistant", answer)  # ✅ Save assistant message

        except Exception as e:
            tb = traceback.format_exc()
            err_msg = f"❌ Error: {e}\n{tb}"
            yield sse(err_msg)
            save_message(sid, "assistant", err_msg)  # ✅ Save even in error

        yield "data: [DONE]\n\n"

    return Response(generate(), mimetype="text/event-stream")


# ---------- Session list ----------
@chat_bp.route("/sessions")
def sessions():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT id, created_at FROM sessions ORDER BY id DESC")
    data = [{"id": r[0], "created_at": r[1]} for r in cur.fetchall()]
    conn.close()
    return jsonify(data)


# ---------- NEW: Session History ----------
@chat_bp.route("/history/<int:session_id>")
def history(session_id):
    """Return all messages for a given session ID"""
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT role, content, created_at FROM messages WHERE session_id=? ORDER BY id ASC",
        (session_id,)
    )
    rows = [
        {"role": r["role"], "content": r["content"], "created_at": r["created_at"]}
        for r in cur.fetchall()
    ]
    conn.close()
    return jsonify(rows)


# ---------- Validation ----------
def validator_explain_and_dryrun(sql: str):
    conn = get_db()
    rows, final_sql, err = guarded_select(sql, [], conn, max_repair_loops=1, planner_callback=None)
    conn.close()
    return (err is None, err, final_sql or sql)


# -------- Initialize Weaviate on module load --------
try:
    init_weaviate()
except Exception as e:
    log.error(f"Failed to initialize Weaviate: {e}")
