#!/usr/bin/env python3
"""
Startup script for the Poultry CCTV Analytics API server.
"""

import uvicorn
import os
import sys

def main():
    """Start the FastAPI server."""
    print("🐔 Starting Poultry CCTV Analytics API Server")
    print("=" * 50)
    
    # Ensure we're in the right directory
    if not os.path.exists("app/main.py"):
        print("❌ Error: app/main.py not found. Please run from project root.")
        sys.exit(1)
    
    print("📡 Server will be available at: http://localhost:8000")
    print("📖 API documentation at: http://localhost:8000/docs")
    print("🔍 Health check at: http://localhost:8000/health")
    print("\nPress Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        uvicorn.run(
            "app.main:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Server error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()