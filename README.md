# musescore-omr-importer — MuseScore 4 OMR Plugin (PDF & Image to MusicXML, 100% Local/Offline)

Open-source **MuseScore 4** QML plugin paired with a local **Python OMR** worker to **scan sheet music** (`.pdf`, `.png`, `.jpg`) and convert **PDF to MusicXML** offline on **macOS, Windows, and Linux** — then open the generated score automatically inside MuseScore 4 via `readScore()`.

**No pre-installed Python required:** The included 1-click installers use [`uv`](https://docs.astral.sh/uv/) to download a self-contained Python 3.11 inside the plugin's `.venv` automatically.

## Features

- **100% Local & Offline OMR:** Runs Optical Music Recognition locally via [`homr`](https://github.com/liebharc/homr) (default) with zero cloud uploads or API keys after the first model download.
- **Cross-Platform (macOS, Windows, Linux):** One-click installers (`install_mac.command`, `install_windows.bat`, `install_linux.sh`) + automatic OS path handling inside QML and Python.
- **PDF & Image Support:** Accepts `.pdf` (rendered locally via `pypdfium2`, no Poppler required), `.png`, and `.jpg`/`.jpeg`.
- **Modular OMR Architecture:** Clean `OmrEngine` interface in `omr_engines/` supporting `homr` out of the box, plus ready-to-use adapters for `oemer` and `Audiveris`.
- **Non-Blocking MuseScore 4 UI:** Launches `omr_worker.py` asynchronously via `QProcess.start()` paired with atomic JSON status polling (`FileIO` + `Timer`) so MuseScore never freezes.
- **Automatic Cleanup & Score Opening:** Removes temporary page renders automatically, keeps `.musicxml` in `<input_folder>/omr_musicxml/`, and opens it in a new MuseScore tab.

## Repository Structure

```text
musescore-omr-importer/
├── omr_importer.qml          # MuseScore 4 QML plugin UI (requiresScore: false)
├── omr_worker.py             # Standalone Python OMR CLI worker
├── omr_engines/              # Modular OMR backends (homr, oemer, audiveris)
├── install_mac.command       # 1-click macOS installer (no Python required)
├── install_windows.bat       # 1-click Windows installer (no Python required)
├── install_linux.sh          # 1-click Linux installer (no Python required)
├── requirements.txt          # Pinned Python dependencies
├── test_worker.sh            # CLI verification script outside MuseScore
├── tests/                    # Hermetic unit tests (pytest) and sample fixtures
└── README.md
```

## Easy Installation (No Python Required)

### Step 1 — Download the plugin into MuseScore 4's `Plugins` folder

Download and unzip (or `git clone`) this repository into your MuseScore 4 `Plugins` directory:

| OS | MuseScore 4 Plugins Folder |
| :--- | :--- |
| **macOS** | `~/Documents/MuseScore4/Plugins/musescore-omr-importer` |
| **Windows** | `%USERPROFILE%\Documents\MuseScore4\Plugins\musescore-omr-importer` |
| **Linux** | `~/Documents/MuseScore4/Plugins/musescore-omr-importer` |

### Step 2 — Run the 1-click installer for your OS

The installer downloads `uv` (if absent), installs a self-contained Python 3.11 inside `.venv`, and installs `homr` + `pypdfium2`:

- **macOS:** Double-click **`install_mac.command`** in Finder *(if macOS warns about an unidentified developer, right-click → Open)*.
- **Windows:** Double-click **`install_windows.bat`** in File Explorer.
- **Linux:** Run in a terminal:
  ```bash
  chmod +x install_linux.sh && ./install_linux.sh
  ```

> **First run note:** On your very first scan, `homr` downloads its neural network weights once into its local cache. Every subsequent scan runs 100% offline.

### Step 3 — Enable the plugin in MuseScore 4

1. Open **MuseScore 4**.
2. Go to **Plugins → Manage Plugins…** (click **Reload plugins** if needed).
3. Enable **OMR Importer (PDF / Image)**.
4. Launch it from **Plugins → Import → OMR Importer (PDF / Image)** (works with no score open).

---

## Manual Developer Installation (Existing Python 3.11+)

```bash
# macOS / Linux
python3.11 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# Windows (PowerShell / CMD)
py -3.11 -m venv .venv
.venv\Scripts\pip.exe install --upgrade pip
.venv\Scripts\pip.exe install -r requirements.txt
```

## CLI Usage & Testing Outside MuseScore

```bash
# macOS / Linux
.venv/bin/python omr_worker.py "/path/to/My Score.pdf" "/path/to/output_folder" --engine homr
./test_worker.sh
.venv/bin/pytest -q

# Windows
.venv\Scripts\python.exe omr_worker.py "C:\path\to\My Score.pdf" "C:\path\to\output_folder" --engine homr
.venv\Scripts\pytest.exe -q
```

## Adding Another OMR Engine (`oemer` or `Audiveris`)

- **oemer:** Install inside `.venv` (`uv pip install --python .venv/bin/python oemer`) and select `oemer` in the plugin dropdown or `--engine oemer`.
- **Audiveris:** Install Audiveris so `audiveris` is on `PATH`, then select `audiveris` in the dropdown or `--engine audiveris`.
- **Custom engine:** Subclass `OmrEngine` in `omr_engines/` and register it in `omr_engines/registry.py`.

## Troubleshooting

- **Spaces or accents in file paths:** Handled automatically on macOS, Windows, and Linux (`file://` URI decoding and quoted `QProcess` arguments).
- **Worker timeout / `.venv` not found:** Re-run `install_mac.command` / `install_windows.bat` / `./install_linux.sh`, or run the CLI command shown in the plugin dialog inside a terminal to inspect stderr.

## License

MIT
