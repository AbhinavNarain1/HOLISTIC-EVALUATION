import subprocess
import sys
import os

def main():
    base_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
    os.chdir(base_dir)

    subprocess.Popen([
        sys.executable,
        "-m",
        "streamlit",
        "run",
        os.path.join(base_dir, "app.py"),
        "--server.headless=true",
        "--server.port=8501"
    ])

if __name__ == "__main__":
    main()
