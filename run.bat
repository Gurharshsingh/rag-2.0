@echo off
echo ===================================================
echo Starting RAG 2.0 Local Environment (Standalone)
echo ===================================================

:: 1. Check if Ollama is running
echo [1/3] Checking Ollama...
tasklist /fi "imagename eq ollama.exe" | find /i "ollama.exe" > nul
if errorlevel 1 (
    echo Ollama is not running! Starting Ollama with llama3.2:1b...
    start cmd /k "ollama run llama3.2:1b"
    timeout /t 5 /nobreak > nul
) else (
    echo Ollama is already running.
)

:: 2. Check if Docker/Qdrant is running
echo [2/3] Checking Qdrant Vector DB...
docker ps | find /i "qdrant" > nul
if errorlevel 1 (
    echo Starting Qdrant via Docker...
    docker run -d -p 6333:6333 -p 6334:6334 qdrant/qdrant
    timeout /t 3 /nobreak > nul
) else (
    echo Qdrant is already running.
)

:: 3. Start Streamlit Frontend
echo [3/3] Starting Streamlit App...
start cmd /k ".\.venv\Scripts\Activate && streamlit run src\ui\app.py"

echo ===================================================
echo All systems go!
echo RAG 2.0 Interface:  http://localhost:8501
echo ===================================================
pause
