#!/usr/bin/env python3
"""Demo launcher script for User Behavior Analytics."""

import subprocess
import sys
from pathlib import Path


def main():
    """Launch the Streamlit demo."""
    demo_path = Path(__file__).parent.parent / "demo" / "app.py"
    
    if not demo_path.exists():
        print(f"Error: Demo file not found at {demo_path}")
        sys.exit(1)
    
    print("Starting User Behavior Analytics Demo...")
    print("The demo will open in your default web browser.")
    print("Press Ctrl+C to stop the demo.")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(demo_path),
            "--server.port", "8501",
            "--server.address", "localhost"
        ])
    except KeyboardInterrupt:
        print("\nDemo stopped by user.")
    except Exception as e:
        print(f"Error starting demo: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
