# Agent_DRIVE

Agent_DRIVE indexes supported files from Google Drive, stores searchable text chunks and Gemini embeddings in a local DynamoDB-compatible service, and retrieves the most relevant chunks for a question.

## How it works

1. Connects to Google Drive using read-only OAuth.
2. Finds supported files, optionally limited to one Drive folder, and compares their modification times with the local index.
3. Extracts text from text files, asks Gemini to describe images or transcribe and summarize audio/video, then splits the result into 1,000-character chunks with 150 characters of overlap.
4. Creates embeddings and stores each file's chunks and vectors in the `drive_chunks` table. File state is stored in `drive_state`.
5. Saves a local snapshot to `data/snapshot.json` so the index can be restored when the DynamoDB-compatible service starts empty.

Search ranks chunks by cosine similarity and prints the top five matches with their score, file name, and a short text excerpt. It does not generate a conversational answer.

## Requirements

- Python and pip
- A Google AI Studio API key for Gemini
- A Google Cloud OAuth client for a desktop application, with the Google Drive API enabled
- A local DynamoDB-compatible service; the default endpoint is Moto at `http://localhost:8000`

The project uses the Drive `drive.readonly` OAuth scope. On first Drive access, a browser window opens for authorization.

## Setup (Windows PowerShell)

Run these commands from the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a `.env` file in the project directory:

```dotenv
GOOGLE_API_KEY=your-google-ai-studio-api-key
DRIVE_FOLDER_ID=your-drive-folder-id
POLL_SECONDS=60
GEMINI_MODEL=gemini-3.5-flash-lite
EMBED_MODEL=gemini-embedding-2-preview
DDB_ENDPOINT=http://localhost:8000
```

`GOOGLE_API_KEY` is required. The other values are optional and default to those shown in the example, except `DRIVE_FOLDER_ID`, which is unset by default. When unset, the agent scans all non-trashed files it can access in Drive.

Download the OAuth client JSON for a desktop application from Google Cloud Console and save it as `credentials.json` in the project directory. The first Drive operation creates `token.json` there after authorization.

## Run

Start Moto in a separate terminal and leave it running:

```powershell
moto_server -p 8000
```

Then, from the project directory with the virtual environment activated:

```powershell
# Scan Drive once and update the index
python agent.py once

# Scan repeatedly (Ctrl+C to stop)
python agent.py watch

# Find the five closest indexed chunks
python agent.py ask "your question"
```

If no command is supplied, the agent runs in watch mode. The watch interval is controlled by `POLL_SECONDS`.

## Supported files

- Text: `text/*` MIME types and `.txt`, `.md`, `.csv`, `.json`, `.log`
- Images: `image/*` MIME types and `.png`, `.jpg`, `.jpeg`
- Audio and video: `audio/*` and `video/*` MIME types and `.mp3`, `.mp4`, `.wav`, `.m4a`

Files larger than 200 MiB are rejected. Other formats, including PDFs and spreadsheets, are not currently indexed.

## Configuration

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `GOOGLE_API_KEY` | Yes | — | Gemini API key used for extraction and embeddings |
| `DRIVE_FOLDER_ID` | No | Unset | Limit scanning to a Drive folder; unset scans all accessible Drive files |
| `POLL_SECONDS` | No | `60` | Delay between scans in watch mode |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Gemini model used to process images and audio/video |
| `EMBED_MODEL` | No | `gemini-embedding-2-preview` | Model used to embed chunks and search queries |
| `DDB_ENDPOINT` | No | `http://localhost:8000` | DynamoDB-compatible service endpoint |

## Local data and security

- `data/snapshot.json` contains indexed text, file metadata, state, and embeddings. Treat it as private local data and do not commit it.
- Keep `.env`, `credentials.json`, and `token.json` private. The root `.gitignore` excludes these files.
- If an API key or OAuth credential has been committed or shared, revoke or rotate it; adding a file to `.gitignore` does not remove it from Git history.
- The program downloads Drive files for processing. Audio/video files of 18 MiB or more are uploaded to Gemini's Files API for processing.

## Troubleshooting

- **DynamoDB connection errors:** Start the Moto service before running any agent command. The service must remain available while the agent runs.
- **Missing API key:** Set `GOOGLE_API_KEY` in `.env`; the key is needed even for the `ask` command.
- **OAuth errors:** Check that the Drive API is enabled and `credentials.json` is a valid desktop OAuth client file. Remove an invalid local `token.json` and authorize again.
- **No results:** Run `python agent.py once` and check its per-file status output. Confirm the file is in the selected folder and uses a supported format.
