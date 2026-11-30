import io, os, sys, time, tempfile, shutil, mimetypes, json, base64
from typing import TypedDict, List
import numpy as np, boto3
from boto3.dynamodb.conditions import Key
from dotenv import load_dotenv
load_dotenv()

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from google import genai
from google.genai import types
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, START, END

BASE = os.path.dirname(os.path.abspath(__file__))
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER_ID = os.getenv("DRIVE_FOLDER_ID") or None
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "60"))
MAX_BYTES = 200 * 1024 * 1024
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2-preview")

# ---------- Local DynamoDB (Moto) ----------
ddb = boto3.resource(
    "dynamodb",
    region_name="ap-south-1",
    aws_access_key_id="local",
    aws_secret_access_key="local",
    endpoint_url=os.getenv("DDB_ENDPOINT", "http://localhost:8000"),
)

def ensure_tables():
    existing = {t.name for t in ddb.tables.all()}
    if "drive_chunks" not in existing:
        ddb.create_table(
            TableName="drive_chunks", BillingMode="PAY_PER_REQUEST",
            KeySchema=[{"AttributeName": "file_id", "KeyType": "HASH"},
                       {"AttributeName": "chunk_id", "KeyType": "RANGE"}],
            AttributeDefinitions=[{"AttributeName": "file_id", "AttributeType": "S"},
                                  {"AttributeName": "chunk_id", "AttributeType": "S"}],
        ).wait_until_exists()
    if "drive_state" not in existing:
        ddb.create_table(
            TableName="drive_state", BillingMode="PAY_PER_REQUEST",
            KeySchema=[{"AttributeName": "k", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "k", "AttributeType": "S"}],
        ).wait_until_exists()

ensure_tables()
chunks_t, state_t = ddb.Table("drive_chunks"), ddb.Table("drive_state")

# ---------- Local persistence (snapshot in project folder) ----------
DATA_DIR = os.path.join(BASE, "data")
SNAP = os.path.join(DATA_DIR, "snapshot.json")

def _scan_all(table):
    resp = table.scan()
    items = resp["Items"]
    while "LastEvaluatedKey" in resp:
        resp = table.scan(ExclusiveStartKey=resp["LastEvaluatedKey"])
        items += resp["Items"]
    return items

def save_snapshot():
    os.makedirs(DATA_DIR, exist_ok=True)
    chunks = []
    for it in _scan_all(chunks_t):
        it = dict(it)
        it["embedding"] = base64.b64encode(it["embedding"].value).decode()
        chunks.append(it)
    state = _scan_all(state_t)
    tmp = SNAP + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"chunks": chunks, "state": state}, f)
    os.replace(tmp, SNAP)
    print(f"Snapshot saved: {SNAP} ({len(chunks)} chunks)")

def load_snapshot():
    if not os.path.exists(SNAP):
        return
    with open(SNAP, encoding="utf-8") as f:
        snap = json.load(f)
    with chunks_t.batch_writer() as b:
        for it in snap["chunks"]:
            it["embedding"] = base64.b64decode(it["embedding"])
            b.put_item(Item=it)
    with state_t.batch_writer() as b:
        for it in snap["state"]:
            b.put_item(Item=it)
    print(f"Restored {len(snap['chunks'])} chunks from {SNAP}")

load_snapshot()

# ---------- Google AI Studio (Gemini) ----------
gclient = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
emb = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

# ---------- Google Drive ----------
def drive():
    tok = os.path.join(BASE, "token.json")
    cred = os.path.join(BASE, "credentials.json")
    creds = Credentials.from_authorized_user_file(tok, SCOPES) if os.path.exists(tok) else None
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            creds = InstalledAppFlow.from_client_secrets_file(cred, SCOPES).run_local_server(port=0)
        with open(tok, "w") as f:
            f.write(creds.to_json())
    return build("drive", "v3", credentials=creds)

def download(svc, file_id) -> bytes:
    buf = io.BytesIO()
    dl = MediaIoBaseDownload(buf, svc.files().get_media(fileId=file_id), chunksize=8 * 1024 * 1024)
    done = False
    while not done:
        _, done = dl.next_chunk()
        if buf.tell() > MAX_BYTES:
            raise RuntimeError("file too large")
    return buf.getvalue()

# ---------- Extractors ----------
def _mime(meta, default):
    m = meta.get("mimeType", "")
    if m and not m.startswith("application/"):
        return m
    return mimetypes.guess_type(meta["name"])[0] or default

def ext_text(data, meta):
    return data.decode("utf-8", errors="ignore")

def ext_image(data, meta):
    part = types.Part.from_bytes(data=data, mime_type=_mime(meta, "image/jpeg"))
    r = gclient.models.generate_content(
        model=GEMINI_MODEL,
        contents=[part, "Describe this image in detail and transcribe any visible text."],
    )
    return r.text or ""

def ext_audio(data, meta):
    mime = _mime(meta, "audio/mpeg")
    prompt = ("Transcribe the speech in full. Then add a short summary and, "
              "for video, a brief description of the visuals.")
    if len(data) < 18 * 1024 * 1024:
        part = types.Part.from_bytes(data=data, mime_type=mime)
        r = gclient.models.generate_content(model=GEMINI_MODEL, contents=[part, prompt])
        return r.text or ""
    d = tempfile.mkdtemp()
    try:
        path = os.path.join(d, "media" + (os.path.splitext(meta["name"])[1] or ".bin"))
        with open(path, "wb") as f:
            f.write(data)
        up = gclient.files.upload(file=path, config=types.UploadFileConfig(mime_type=mime))
        while gclient.files.get(name=up.name).state.name == "PROCESSING":
            time.sleep(3)
        r = gclient.models.generate_content(model=GEMINI_MODEL, contents=[up, prompt])
        try:
            gclient.files.delete(name=up.name)
        except Exception:
            pass
        return r.text or ""
    finally:
        shutil.rmtree(d, ignore_errors=True)

def pick_extractor(meta):
    m, n = meta["mimeType"], meta["name"].lower()
    if m.startswith("text/") or n.endswith((".txt", ".md", ".csv", ".json", ".log")):
        return ext_text
    if m.startswith("image/") or n.endswith((".png", ".jpg", ".jpeg")):
        return ext_image
    if m.startswith(("audio/", "video/")) or n.endswith((".mp3", ".mp4", ".wav", ".m4a")):
        return ext_audio
    return None

# ---------- LangGraph ----------
class S(TypedDict, total=False):
    meta: dict
    removed: bool
    data: bytes
    text: str
    chunks: List[str]
    vectors: List[List[float]]
    status: str

svc = None

def n_fetch(s):
    if s.get("removed"):
        return {"status": "delete"}
    if pick_extractor(s["meta"]) is None:
        return {"status": "skip"}
    return {"data": download(svc, s["meta"]["id"])}

def n_extract(s):
    return {"text": pick_extractor(s["meta"])(s["data"], s["meta"]).strip(), "data": b""}

def n_chunk(s):
    return {"chunks": splitter.split_text(s["text"]) if s["text"] else []}

def n_embed(s):
    return {"vectors": emb.embed_documents(s["chunks"]) if s["chunks"] else []}

def delete_file(file_id):
    resp = chunks_t.query(
        KeyConditionExpression=Key("file_id").eq(file_id),
        ProjectionExpression="file_id, chunk_id",
    )
    items = resp["Items"]
    while "LastEvaluatedKey" in resp:
        resp = chunks_t.query(
            KeyConditionExpression=Key("file_id").eq(file_id),
            ProjectionExpression="file_id, chunk_id",
            ExclusiveStartKey=resp["LastEvaluatedKey"],
        )
        items += resp["Items"]
    with chunks_t.batch_writer() as b:
        for it in items:
            b.delete_item(Key={"file_id": it["file_id"], "chunk_id": it["chunk_id"]})

def n_store(s):
    m = s["meta"]
    delete_file(m["id"])
    with chunks_t.batch_writer() as b:
        for i, (t, v) in enumerate(zip(s["chunks"], s["vectors"])):
            b.put_item(Item={
                "file_id": m["id"], "chunk_id": f"{i:05d}", "name": m["name"],
                "mimeType": m["mimeType"], "modified": m.get("modifiedTime", ""),
                "text": t, "embedding": np.asarray(v, dtype=np.float32).tobytes(),
            })
    return {"status": f"indexed {len(s['chunks'])} chunks"}

def n_delete(s):
    delete_file(s["meta"]["id"])
    return {"status": "deleted"}

def route(s):
    st = s.get("status")
    return st if st in ("skip", "delete") else "extract"

g = StateGraph(S)
for name, fn in [("fetch", n_fetch), ("extract", n_extract), ("chunk", n_chunk),
                 ("embed", n_embed), ("store", n_store), ("delete", n_delete)]:
    g.add_node(name, fn)
g.add_edge(START, "fetch")
g.add_conditional_edges("fetch", route, {"extract": "extract", "delete": "delete", "skip": END})
g.add_edge("extract", "chunk")
g.add_edge("chunk", "embed")
g.add_edge("embed", "store")
g.add_edge("store", END)
g.add_edge("delete", END)
app = g.compile()

def process(meta, removed=False):
    try:
        out = app.invoke({"meta": meta, "removed": removed})
        print(f"[{time.strftime('%H:%M:%S')}] {meta.get('name') or meta['id']}: {out.get('status')}")
        time.sleep(2)   # gentle pacing for the free tier
    except Exception as e:
        print(f"[error] {meta.get('name') or meta['id']}: {e}")

# ---------- Change scanner ----------
FIELDS = ("nextPageToken,newStartPageToken,"
          "changes(fileId,removed,file(id,name,mimeType,modifiedTime,trashed,parents))")

def _scan_once():
    global svc
    svc = svc or drive()
    t = state_t.get_item(Key={"k": "page_token"}).get("Item")
    if not t:
        q = "trashed=false and mimeType!='application/vnd.google-apps.folder'"
        if FOLDER_ID:
            q += f" and '{FOLDER_ID}' in parents"
        page = None
        while True:
            r = svc.files().list(q=q, pageToken=page, pageSize=100,
                                 fields="nextPageToken,files(id,name,mimeType,modifiedTime)").execute()
            for f in r["files"]:
                process(f)
            page = r.get("nextPageToken")
            if not page:
                break
        token = svc.changes().getStartPageToken().execute()["startPageToken"]
        state_t.put_item(Item={"k": "page_token", "v": token})
        return
    page = t["v"]
    while page:
        r = svc.changes().list(pageToken=page, fields=FIELDS, includeRemoved=True).execute()
        for c in r.get("changes", []):
            f = c.get("file")
            if c.get("removed") or (f and f.get("trashed")):
                process({"id": c["fileId"], "name": "", "mimeType": ""}, removed=True)
            elif f and f["mimeType"] != "application/vnd.google-apps.folder":
                if FOLDER_ID and FOLDER_ID not in f.get("parents", []):
                    continue
                process(f)
        if "newStartPageToken" in r:
            state_t.put_item(Item={"k": "page_token", "v": r["newStartPageToken"]})
            break
        page = r.get("nextPageToken")

def scan_once():
    try:
        _scan_once()
    finally:
        save_snapshot()

# ---------- Query ----------
def search(question, k=5):
    qv = np.asarray(emb.embed_query(question), dtype=np.float32)
    items = _scan_all(chunks_t)
    sc = []
    for it in items:
        v = np.frombuffer(it["embedding"].value, dtype=np.float32)
        sc.append((float(qv @ v / (np.linalg.norm(qv) * np.linalg.norm(v) + 1e-9)), it))
    return sorted(sc, key=lambda x: -x[0])[:k]

# ---------- Entry point (keep last) ----------
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "watch"
    if cmd == "ask":
        for s, it in search(" ".join(sys.argv[2:])):
            print(f"{s:.3f} [{it['name']}] {it['text'][:200]!r}")
    elif cmd == "once":
        scan_once()
    else:
        print(f"Watching Drive every {POLL_SECONDS}s. Ctrl+C to stop.")
        while True:
            try:
                scan_once()
            except Exception as e:
                print("scan error:", e)
            time.sleep(POLL_SECONDS)