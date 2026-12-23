"""Opal Setup.exe: installs Opal.exe into %LOCALAPPDATA%\\Programs\\Opal, checks your GPU/RAM,
lets you pick compatible local AI studios to download, and adds Start menu / desktop shortcuts.
Usage: "Opal Setup.exe"  |  "Opal Setup.exe" --uninstall      (built by build_app.py)"""
import ctypes
import os
import shutil
import subprocess
import sys
import threading
import winreg
from pathlib import Path
import webview

FROZEN = getattr(sys, "frozen", False)
BUNDLE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
HERE = Path(sys.executable if FROZEN else __file__).resolve().parent
APPDIR = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Opal"
KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Opal"
SHORTCUTS = [("Opal", ""), ("Opal Code", "code")]
UNINSTALL = "--uninstall" in sys.argv

sys.path.insert(0, str(BUNDLE))
try:
    from opal import hardware
except Exception:
    hardware = None

try:
    import huggingface_hub  # noqa: F401 - ensure PyInstaller bundles HF client for GUI downloads
except Exception:
    pass


def opal_folder():
    """The project folder holding Opal's models: where setup sits, or the one recorded at install time."""
    for p in (HERE, HERE.parent, HERE.parent.parent):
        if (p / "server.py").exists() and (p / ".venv").exists():
            return p
    f = APPDIR / "opal_home.txt"
    return Path(f.read_text(encoding="utf-8-sig").strip()) if f.exists() else None


HOME = opal_folder()
PROGRESS = {"msg": "Preparing installation...", "done": 0, "total": 1}
PROG_LOCK = threading.Lock()


def _set_progress(msg: str, done: int | None = None, total: int | None = None):
    with PROG_LOCK:
        PROGRESS["msg"] = msg
        if done is not None:
            PROGRESS["done"] = done
        if total is not None:
            PROGRESS["total"] = total


def powershell(script, **env):
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        check=True,
        env={**os.environ, **env},
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def folder(csidl):
    buf = ctypes.create_unicode_buffer(260)
    if ctypes.windll.shell32.SHGetFolderPathW(None, csidl, None, 0, buf):
        raise RuntimeError("Windows didn't say where the desktop / Start menu folder is.")
    return Path(buf.value)


FOLDERS = {"Desktop": 0x10, "Programs": 0x02}


def remove_shortcuts():
    for name, _ in SHORTCUTS:
        for csidl in FOLDERS.values():
            (folder(csidl) / f"{name}.lnk").unlink(missing_ok=True)


def install(desktop, start_menu, code, studios=None):
    selected = [str(s) for s in (studios or []) if s]
    total_steps = 1 + len(selected)
    _set_progress("Installing Opal app and shortcuts...", 0, total_steps)

    APPDIR.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(BUNDLE / "Opal.exe", APPDIR / "Opal.exe")
        if not HOME:
            shutil.copytree(BUNDLE / "payload", APPDIR, dirs_exist_ok=True)
            (APPDIR / "checkpoints").mkdir(exist_ok=True)
    except PermissionError:
        raise RuntimeError("Opal is open. Close it, then try again.")

    if Path(sys.executable).resolve() != (APPDIR / "Opal Setup.exe").resolve() and FROZEN:
        shutil.copy2(sys.executable, APPDIR / "Opal Setup.exe")
    if HOME:
        (APPDIR / "opal_home.txt").write_text(str(HOME), encoding="utf-8")
    else:
        (APPDIR / "opal_home.txt").unlink(missing_ok=True)

    remove_shortcuts()
    exe = APPDIR / "Opal.exe"
    for name, arg in SHORTCUTS[: 2 if code else 1]:
        for where, on in (("Desktop", desktop), ("Programs", start_menu)):
            if on:
                powershell(
                    "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:P);"
                    "$s.TargetPath = $env:T; $s.Arguments = $env:A; $s.WorkingDirectory = $env:W; $s.IconLocation = \"$env:T,0\";"
                    "$s.Description = $env:D; $s.Save()",
                    P=str(folder(FOLDERS[where]) / f"{name}.lnk"),
                    T=str(exe),
                    A=arg,
                    W=str(APPDIR),
                    D="Opal's coding agent" if arg else "Chat with Opal",
                )

    size = sum(f.stat().st_size for f in APPDIR.iterdir() if f.is_file()) // 1024
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, KEY) as k:
        for field, value in (
            ("DisplayName", "Opal"),
            ("DisplayIcon", f"{exe},0"),
            ("Publisher", "Opal"),
            ("DisplayVersion", "1.0"),
            ("InstallLocation", str(APPDIR)),
            ("UninstallString", f'"{APPDIR / "Opal Setup.exe"}" --uninstall'),
        ):
            winreg.SetValueEx(k, field, 0, winreg.REG_SZ, value)
        for field, value in (("NoModify", 1), ("NoRepair", 1), ("EstimatedSize", size)):
            winreg.SetValueEx(k, field, 0, winreg.REG_DWORD, value)

    if selected:
        import download_models
        download_models.ROOT = HOME or APPDIR
        for i, studio in enumerate(selected, 1):
            label = download_models.STUDIOS.get(studio, {}).get("name", studio)
            _set_progress(f"Downloading {label} ({i}/{len(selected)})...", i - 1, total_steps)
            download_models.download_studio(studio, include_gated=bool(os.environ.get("HF_TOKEN")))

    _set_progress("Finished!", total_steps, total_steps)


removed = {"yes": False}


def uninstall():
    """Removes shortcuts, Settings > Apps entry, and installed .exe files. User models/chats stay untouched."""
    remove_shortcuts()
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, KEY)
    except FileNotFoundError:
        pass
    removed["yes"] = True


class Api:
    def setup(self):
        return {
            "mode": "uninstall" if UNINSTALL else "install",
            "folder": str(HOME or APPDIR),
            "trained": ((HOME or APPDIR) / "models" / "qwen3.5-4b-q8_0.gguf").exists(),
        }

    def hardware(self, _=None):
        if hardware:
            return hardware.detect()
        return {"ram_gb": 0.0, "gpu_name": "Unknown", "vram_gb": 0.0, "nvidia": False, "tier": "cpu", "summary": "", "studios": []}

    def progress(self, _=None):
        with PROG_LOCK:
            return dict(PROGRESS)

    def _do(self, fn, *a):
        try:
            fn(*a)
            return {"ok": True}
        except Exception as e:
            return {"error": str(e)}

    def install(self, o):
        return self._do(
            install,
            bool(o.get("desktop")),
            bool(o.get("start")),
            bool(o.get("code")),
            o.get("studios") or [],
        )

    def uninstall(self, _=None):
        return self._do(uninstall)

    def launch(self, _=None):
        return self._do(lambda: subprocess.Popen([str(APPDIR / "Opal.exe")], cwd=APPDIR))

    def close(self, _=None):
        window.destroy()


if __name__ == "__main__":
    window = webview.create_window(
        "Uninstall Opal" if UNINSTALL else "Opal Setup",
        str(BUNDLE / "ui" / "installer.html"),
        js_api=Api(),
        width=920,
        height=720,
        resizable=False,
        background_color="#ffffff",
    )
    webview.start(private_mode=True)
    if removed["yes"] and APPDIR.exists():
        if Path(sys.executable).resolve().parent == APPDIR.resolve():
            subprocess.Popen(f'cmd /c ping 127.0.0.1 -n 3 >nul & rmdir /s /q "{APPDIR}"', creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            shutil.rmtree(APPDIR, ignore_errors=True)
