"""
NeuroQ-XAI: Server Launcher Script
Starts the FastAPI application with Uvicorn serving the API and Dashboard.
"""

import uvicorn
import os
import sys

# Ensure backend path is in sys.path
backend_dir = os.path.join(os.path.dirname(__file__), "backend")
sys.path.insert(0, backend_dir)

if __name__ == "__main__":
    print("=========================================================================")
    print(" Starting NeuroQ-XAI Multimodal Healthcare Platform")
    print(" API Documentation : http://localhost:8000/docs")
    print(" Web Dashboard     : http://localhost:8000/")
    print("=========================================================================")
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, reload=False)
