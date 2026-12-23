"""Opal Setup.exe: installs Opal.exe into %LOCALAPPDATA%\\Programs\\Opal, adds Start menu / desktop shortcuts and a
Settings > Apps entry. Opal's models stay in the project folder.
Usage: "Opal Setup.exe"  |  "Opal Setup.exe" --uninstall      (built by build_app.py)"""
import ctypes, os, shutil, subprocess, sys, winreg
from pathlib import Path
import webview

FROZEN = getattr(sys, "frozen", False)
BUNDLE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))        # files packed inside the .exe
HERE = Path(sys.executable if FROZEN else __file__).resolve().parent
APPDIR = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Opal"
KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Opal"
SHORTCUTS = [("Opal", ""), ("Opal Code", "code")]                                # name, Opal.exe argument
UNINSTALL = "--uninstall" in sys.argv


def opal_folder():
    """The project folder holding Opal's model: where this setup sits, or the one recorded at install time."""
    for p in (HERE, HERE.parent, HERE.parent.parent):
        if (p / "server.py").exists() and (p / ".venv").exists():
            return p
    f = APPDIR / "opal_home.txt"
    return Path(f.read_text(encoding="utf-8-sig").strip()) if f.exists() else None


HOME = opal_folder()


def powershell(script, **env):
    """Runs a PowerShell snippet; values go in as environment variables so paths never need quoting."""
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], check=True,
                   env={**os.environ, **env}, creationflags=subprocess.CREATE_NO_WINDOW)


def folder(csidl):
    """A Windows special folder (follows OneDrive-moved desktops): 0x10 = Desktop, 0x02 = Start menu Programs."""
    buf = ctypes.create_unicode_buffer(260)
    if ctypes.windll.shell32.SHGetFolderPathW(None, csidl, None, 0, buf):
        raise RuntimeError("Windows didn't say where the desktop / Start menu folder is.")
    return Path(buf.value)


FOLDERS = {"Desktop": 0x10, "Programs": 0x02}


def remove_shortcuts():
    for name, _ in SHORTCUTS:
        for csidl in FOLDERS.values():
            (folder(csidl) / f"{name}.lnk").unlink(missing_ok=True)


def install(desktop, start_menu, code):
    APPDIR.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(BUNDLE / "Opal.exe", APPDIR / "Opal.exe")
        if not HOME:                                     # a normal PC: Opal runs from the install folder itself
            shutil.copytree(BUNDLE / "payload", APPDIR, dirs_exist_ok=True)
            (APPDIR / "checkpoints").mkdir(exist_ok=True)
    except PermissionError:
        raise RuntimeError("Opal is open. Close it, then try again.")
    if Path(sys.executable).resolve() != (APPDIR / "Opal Setup.exe").resolve() and FROZEN:
        shutil.copy2(sys.executable, APPDIR / "Opal Setup.exe")                  # kept for uninstalling
    if HOME:                                             # a developer's project folder: Opal runs from there
        (APPDIR / "opal_home.txt").write_text(str(HOME), encoding="utf-8")
    else:
        (APPDIR / "opal_home.txt").unlink(missing_ok=True)
    remove_shortcuts()                                                           # re-running setup replaces old choices
    exe = APPDIR / "Opal.exe"
    for name, arg in SHORTCUTS[:2 if code else 1]:
        for where, on in (("Desktop", desktop), ("Programs", start_menu)):
            if on:
                powershell("$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:P);"
                           "$s.TargetPath = $env:T; $s.Arguments = $env:A; $s.WorkingDirectory = $env:W; $s.IconLocation = \"$env:T,0\";"
                           "$s.Description = $env:D; $s.Save()",
                           P=str(folder(FOLDERS[where]) / f"{name}.lnk"), T=str(exe), A=arg, W=str(APPDIR),
                           D="Opal's coding agent" if arg else "Chat with Opal")
    size = sum(f.stat().st_size for f in APPDIR.iterdir() if f.is_file()) // 1024
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, KEY) as k:                  # per-user: no admin rights needed
        for field, value in (("DisplayName", "Opal"), ("DisplayIcon", f"{exe},0"), ("Publisher", "Opal"),
                             ("DisplayVersion", "1.0"), ("InstallLocation", str(APPDIR)),
                             ("UninstallString", f'"{APPDIR / "Opal Setup.exe"}" --uninstall')):
            winreg.SetValueEx(k, field, 0, winreg.REG_SZ, value)
        for field, value in (("NoModify", 1), ("NoRepair", 1), ("EstimatedSize", size)):
            winreg.SetValueEx(k, field, 0, winreg.REG_DWORD, value)


removed = {"yes": False}


def uninstall():
    """Removes the shortcuts, the Settings > Apps entry and the installed .exe files. Opal's project folder,
    models and saved chats are left alone."""
    remove_shortcuts()
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, KEY)
    except FileNotFoundError:
        pass
    removed["yes"] = True


class Api:
    def setup(self):
        return {"mode": "uninstall" if UNINSTALL else "install", "folder": str(HOME or APPDIR),
                "trained": ((HOME or APPDIR) / "models" / "qwen3.5-4b-q8_0.gguf").exists()}

    def _do(self, fn, *a):
        try:
            fn(*a)
            return {"ok": True}
        except Exception as e:                                       # shown on the page instead of failing silently
            return {"error": str(e)}

    def install(self, o):
        return self._do(install, bool(o.get("desktop")), bool(o.get("start")), bool(o.get("code")))

    def uninstall(self, _=None):
        return self._do(uninstall)

    def launch(self, _=None):
        return self._do(lambda: subprocess.Popen([str(APPDIR / "Opal.exe")], cwd=APPDIR))

    def close(self, _=None):
        window.destroy()


if __name__ == "__main__":
    window = webview.create_window("Uninstall Opal" if UNINSTALL else "Opal Setup", str(BUNDLE / "ui" / "installer.html"),
                                   js_api=Api(), width=900, height=680, resizable=False, background_color="#ffffff")
    webview.start(private_mode=True)
    if removed["yes"] and APPDIR.exists():
        if Path(sys.executable).resolve().parent == APPDIR.resolve():
            # this .exe is inside the folder being removed: delete it a moment after it exits
            subprocess.Popen(f'cmd /c ping 127.0.0.1 -n 3 >nul & rmdir /s /q "{APPDIR}"', creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            shutil.rmtree(APPDIR, ignore_errors=True)
