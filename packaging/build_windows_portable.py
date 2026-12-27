"""
Build a zero-install Portable Windows distribution of the Spatial Audio Demonstration System.

Produces:
  - <out_dir>/SpatialAudioDemo/SpatialAudioDemo.exe  (PyInstaller --onedir bundle)
  - <out_dir>/SpatialAudioDemo_Windows_Portable.zip  (ready to send to SIPL lab staff)

Usage:
  python packaging/build_windows_portable.py [--work-dir <dir>] [--out-dir <dir>]
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

LAB_GUIDE_TEXT = """\
========================================================================
  Spatial Audio Demonstration System — Lab Quick-Start Guide
  מערכת הדגמה לשמע מרחבי תלת-ממדי בזמן אמת (SIPL, הטכניון)
========================================================================

[עברית — הפעלה מהירה לצוות המעבדה (ללא התקנה)]
1. חברו אוזניות סטריאו רגילות למחשב (האפקט הבינאוראלי מיועד לאוזניות בלבד).
2. חלצו את תיקיית SpatialAudioDemo במלואה מתוך קובץ ה-ZIP (למשל לשולחן העבודה).
   חשוב: אין להריץ ישירות מתוך חלון ה-ZIP לפני חילוץ.
3. לחצו פעמיים על הקובץ:  SpatialAudioDemo.exe
   (אם Windows SmartScreen מציג התראה על קובץ לא חתום:
    לחצו על "מידע נוסף / More info" ואז "הפעל בכל זאת / Run anyway".)
4. בחלון שנפתח:
   - לחצו Play (או רווח) וגררו את מקור הקול על הכדור התלת-ממדי (במבט העל הטבעות ±30° / ±60° מציינות זווית הגבהה).
   - לשונית Audio: החלפת שירי הדגמה ודיבור (French Numbers (Speech).mp3), סצנות מסוק/יתוש, אותות בדיקה או טעינת קובץ SOFA אחר.
   - לשונית Path: מסלולי תנועה אוטומטיים (Circle, Spiral וכו'), הקלטת מחווה וייצוא WAV.
   - לשונית Settings: השוואת A/B חיה בין Log-Mag+ITD, Barycentric ו-Nearest, וכיבוי/הדלקת Crossfade.
     טיפ האזנה להבדל מובהק:
     * השוואת שיטות: בחרו Pink noise בלשונית Audio, קבעו az 90° ו-el +7.5° (אמצע הפער בין הטבעות), והחליפו בין Log-Mag+ITD ל-Barycentric.
     * השוואת Crossfade: קבעו Max speed = 0 ב-Settings, כבו Crossfade ולחצו לסירוגין Left / Right בלשונית Position.
   - לשונית Game: משחק האיכון העיוור (מדד 3) וייצוא תוצאות ל-CSV.
5. הוספת קבצי אודיו אישיים: העתיקו כל קובץ MP3 / WAV / FLAC / OGG לתיקייה input\\
   (או פתחו ישירות מתוך לשונית Audio). הקלטות וייצוא נשמרים בתיקייה output\\.

------------------------------------------------------------------------

[English — Quick Start (No Python Required)]
1. Plug in standard stereo headphones (required for binaural HRTF cues).
2. Extract the entire ZIP archive to a local folder before launching.
3. Double-click:  SpatialAudioDemo.exe
   (If Windows SmartScreen appears, click "More info" -> "Run anyway".)
4. Controls:
   - Left-drag on 3D sphere or 2D Top/Side dials: move sound source live (Top view rings mark ±30° / ±60° elevation)
   - Right-drag / scroll on 3D sphere: orbit camera and zoom
   - Arrow keys (+ Shift for 1 deg steps) | Space: Play/Pause | Home: Reset to front
   - Keys 1-5: switch camera views | Enter: submit guess in Localization Game
   - Tip to hear DSP A/B differences: play Pink noise at az 90°, el +7.5° for Log-Mag+ITD vs. Barycentric; set Max speed = 0 and click Left/Right for Crossfade ON vs. OFF.
5. Demo music & speech tracks (including French Numbers (Speech).mp3) are bundled in input\\; drop custom .mp3/.wav/.flac/.ogg tracks there too. Exports go to output\\.

Authors: Itai Barzilai & Ofri Zahavi | Supervisor: Hadas Ofir
SIPL — Signal & Image Processing Lab, Viterbi ECE, Technion (P 10799-2-26)
"""


def find_existing_delay_cache(sofa_path: Path, n_fft: int = 1024) -> Path | None:
    appdata = Path(os.environ.get("APPDATA", Path.home())) / "SpatialAudioDemo" / "cache"
    stat = sofa_path.stat()
    prefix = f"{sofa_path.stem}_{stat.st_size}_"
    suffix = f"_n{n_fft}_delays.npy"
    if appdata.is_dir():
        for p in sorted(appdata.glob(f"{prefix}*{suffix}"), key=lambda x: x.stat().st_mtime, reverse=True):
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description="Build Windows Portable Spatial Audio App.")
    parser.add_argument("--work-dir", type=Path, default=PROJECT_DIR / "packaging" / "build")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "packaging" / "dist")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    out_dir = args.out_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    app_name = "SpatialAudioDemo"
    dist_app_dir = out_dir / app_name
    if dist_app_dir.exists():
        shutil.rmtree(dist_app_dir)

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name", app_name,
        "--distpath", str(out_dir),
        "--workpath", str(work_dir / "pyi_work"),
        "--specpath", str(work_dir),
        "--paths", str(PROJECT_DIR),
        # Local modules imported lazily inside spawned AudioProcess / RenderJob
        "--hidden-import", "audio_engine",
        "--hidden-import", "audio_process",
        "--hidden-import", "dsp_engine",
        "--hidden-import", "import_export_audio",
        "--hidden-import", "localization_game",
        "--hidden-import", "read_sofa",
        "--hidden-import", "scenes",
        "--hidden-import", "spatial_parser",
        "--hidden-import", "trajectory",
        # Third-party binary / Cython hidden imports
        "--hidden-import", "scipy.special._cdflib",
        "--hidden-import", "scipy.spatial.transform._rotation_groups",
        "--collect-submodules", "h5py",
        "--collect-binaries", "h5py",
        "--collect-binaries", "sounddevice",
        "--collect-data", "_sounddevice_data",
        "--collect-binaries", "soundfile",
        "--collect-data", "_soundfile_data",
        # Exclude heavy unused libraries so the portable ZIP stays lean and fast
        "--exclude-module", "matplotlib",
        "--exclude-module", "tkinter",
        "--exclude-module", "PIL",
        "--exclude-module", "pygame",
        "--exclude-module", "netCDF4",
        "--exclude-module", "cftime",
        "--exclude-module", "sofar",
        "--exclude-module", "IPython",
        "--exclude-module", "pytest",
        "--exclude-module", "PyQt6.QtWebEngineCore",
        "--exclude-module", "PyQt6.QtWebEngineWidgets",
        "--exclude-module", "PyQt6.QtQml",
        "--exclude-module", "PyQt6.QtQuick",
        "--exclude-module", "PyQt6.Qt3DCore",
        "--exclude-module", "PyQt6.QtMultimedia",
        "--exclude-module", "PyQt6.QtSql",
        "--exclude-module", "PyQt6.QtPdf",
        str(PROJECT_DIR / "spatial_gui.py"),
    ]

    print("Running PyInstaller...")
    subprocess.run(cmd, check=True)

    # 1. Copy SOFA HRTF dataset right next to SpatialAudioDemo.exe
    sofa_src = PROJECT_DIR / "D2_44K_16bit_256tap_FIR_SOFA.sofa"
    if not sofa_src.is_file():
        raise FileNotFoundError(f"Missing SOFA file: {sofa_src}")
    shutil.copy2(sofa_src, dist_app_dir / sofa_src.name)

    # 2. Bundle pre-computed delay cache (mtime-independent) for < 1s first-run startup!
    cache_dst_dir = dist_app_dir / "cache"
    cache_dst_dir.mkdir(exist_ok=True)
    cached_npy = find_existing_delay_cache(sofa_src, n_fft=1024)
    if cached_npy is not None:
        bundled_name = f"{sofa_src.stem}_{sofa_src.stat().st_size}_n1024_delays.npy"
        shutil.copy2(cached_npy, cache_dst_dir / bundled_name)
        print(f"Bundled pre-computed delay cache -> cache/{bundled_name}")
    else:
        print("Computing delay cache so first launch on lab PCs is instant...")
        sys.path.insert(0, str(PROJECT_DIR))
        from spatial_parser import load_spatial_data
        from dsp_engine import Spatializer
        data = load_spatial_data(sofa_src)
        sp = Spatializer(data["hrir_left"], data["hrir_right"], data["inverse_matrices"], data["triangles"])
        bundled_name = f"{sofa_src.stem}_{sofa_src.stat().st_size}_n{sp.N}_delays.npy"
        sp.prepare_logmag(str(cache_dst_dir / bundled_name))
        print(f"Generated pre-computed delay cache -> cache/{bundled_name}")

    # 3. Copy demo input audio tracks & create visible output/ folder
    input_dst = dist_app_dir / "input"
    input_dst.mkdir(exist_ok=True)
    input_src = PROJECT_DIR / "input"
    audio_exts = {".mp3", ".wav", ".flac", ".ogg"}
    if input_src.is_dir():
        for f in sorted(input_src.iterdir()):
            if f.is_file() and f.suffix.lower() in audio_exts:
                shutil.copy2(f, input_dst / f.name)
    (dist_app_dir / "output").mkdir(exist_ok=True)

    # 4. Write bilingual Quick-Start Guide inside the extracted folder
    (dist_app_dir / "README_QUICK_START.txt").write_text(LAB_GUIDE_TEXT, encoding="utf-8-sig")

    # 5. Create compressed ZIP archive
    zip_path = out_dir / "SpatialAudioDemo_Windows_Portable.zip"
    if zip_path.exists():
        zip_path.unlink()
    print(f"Zipping portable distribution -> {zip_path} ...")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(dist_app_dir.rglob("*")):
            arcname = file_path.relative_to(out_dir)
            if file_path.is_dir():
                if not any(file_path.iterdir()):
                    zf.writestr(str(arcname).replace("\\", "/") + "/", "")
            else:
                zf.write(file_path, arcname)

    dir_mb = sum(p.stat().st_size for p in dist_app_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"DONE! Unpacked folder: {dir_mb:.1f} MB | Portable ZIP: {zip_mb:.1f} MB")
    print(f"EXE: {dist_app_dir / (app_name + '.exe')}")
    print(f"ZIP: {zip_path}")


if __name__ == "__main__":
    main()
