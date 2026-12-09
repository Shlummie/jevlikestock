"""One local launcher. A second launch opens the existing port instead of a worker."""
import os
import sys
import urllib.request
import webbrowser
from .config import ROOT, load_config


def main():
    os.chdir(ROOT)
    cfg = load_config()
    url = f"http://127.0.0.1:{cfg.port}"
    try:
        with urllib.request.urlopen(url + "/_stcore/health", timeout=1) as response:
            if response.status == 200:
                print("Opening the existing local dashboard.")
                webbrowser.open(url)
                return
    except OSError:
        pass
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(ROOT / "app.py"), "--server.address=127.0.0.1",
                f"--server.port={cfg.port}", "--server.fileWatcherType=none",
                "--browser.gatherUsageStats=false", "--server.headless=false",
                "--theme.base=dark", "--theme.primaryColor=#8cc9b4",
                "--theme.backgroundColor=#10171e", "--theme.secondaryBackgroundColor=#151f29",
                "--theme.textColor=#e8edf1"]
    cli.main()


if __name__ == "__main__":
    main()
