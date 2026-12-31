#IMPORT
from pathlib import Path
import modules.costanti as costanti
from modules.offline import run_offline
import uvicorn
import modules.http as http

if __name__ == "__main__":
    if not (costanti.ARCHIVE.exists() and Path(costanti.DOCSTORE_DIR).exists()):
        run_offline()

    uvicorn.run(http.risk_reader, host="127.0.0.1", port=8001)