"""
AutoHeal Data Pipeline — Entry Point
=====================================
Launch the Streamlit interface with a single command::

    python run.py

Or directly::

    streamlit run interface/streamlit_app.py
"""

import os
import subprocess
import sys


def main() -> None:
    """Launch the Streamlit app from the interface package."""
    app_path = os.path.join(os.path.dirname(__file__), "interface", "streamlit_app.py")
    subprocess.run([sys.executable, "-m", "streamlit", "run", app_path], check=True)


if __name__ == "__main__":
    main()
