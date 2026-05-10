#!/usr/bin/env python3
"""Install BitPredict Windows desktop shortcut.

Run from inside the project directory:
    venv/bin/python scripts/install_desktop_icon.py

What it does:
  1. Draws the Bitcoin orange-B icon using Pillow (no Qt dependency)
  2. Saves a multi-size bitpredict.ico in the project root
  3. Writes bitpredict.vbs (hidden-window WSL launcher) in the project root
  4. Creates BitPredict.lnk on the Windows Desktop via PowerShell
  5. Prints confirmation and the UNC path the shortcut uses
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("Pillow not installed. Run:  venv/bin/pip install Pillow")
    sys.exit(1)

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
ICO_PATH     = PROJECT_ROOT / "bitpredict2.ico"
_OLD_ICO     = PROJECT_ROOT / "bitpredict.ico"
VBS_PATH     = PROJECT_ROOT / "bitpredict.vbs"

# ── Icon drawing ──────────────────────────────────────────────────────────────

_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def make_btc_icon(size: int) -> "Image.Image":
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([0, 0, size - 1, size - 1], fill=(247, 147, 26, 255))

    font_size = int(size * 0.58)
    font = ImageFont.truetype(_FONT_PATH, font_size)
    bbox = draw.textbbox((0, 0), "₿", font=font)
    glyph_w = bbox[2] - bbox[0]
    glyph_h = bbox[3] - bbox[1]
    x = (size - glyph_w) // 2 - bbox[0]
    y = (size - glyph_h) // 2 - bbox[1]
    draw.text((x, y), "₿", font=font, fill=(255, 255, 255, 255))
    return img


def generate_ico(output: Path) -> None:
    sizes = [256, 128, 64, 48, 32, 16]
    images = [make_btc_icon(s) for s in sizes]
    # PIL ICO: save largest first, append rest
    images[0].save(
        output,
        format="ICO",
        sizes=[(s, s) for s in sizes],
        append_images=images[1:],
    )
    print(f"  Generated {output}  ({output.stat().st_size // 1024} KB)")


# ── Windows username detection ────────────────────────────────────────────────

_SYSTEM_FOLDERS = {"All Users", "Default", "Default User", "Public"}


def detect_windows_user() -> str:
    users_dir = Path("/mnt/c/Users")
    if not users_dir.exists():
        raise RuntimeError("/mnt/c/Users not found — is WSL2 running with Windows C: mounted?")
    candidates = [
        d.name for d in users_dir.iterdir()
        if d.is_dir() and d.name not in _SYSTEM_FOLDERS
    ]
    # Prefer the one that has a Desktop subfolder
    with_desktop = [u for u in candidates if (users_dir / u / "Desktop").exists()]
    if with_desktop:
        return with_desktop[0]
    if candidates:
        return candidates[0]
    raise RuntimeError(f"No non-system user found in /mnt/c/Users: {list(users_dir.iterdir())}")


# ── VBScript launcher ─────────────────────────────────────────────────────────

def write_vbs(vbs_path: Path) -> None:
    vbs_content = (
        'Set oShell = CreateObject("WScript.Shell")\r\n'
        'oShell.Run "wsl.exe -d Ubuntu -- bash -lc '
        "'cd ~/btc_signals && venv/bin/python bitpredict.py'\""
        ", 0, False\r\n"
    )
    vbs_path.write_text(vbs_content, encoding="utf-8")
    print(f"  Written {vbs_path}")


# ── Windows shortcut via PowerShell ──────────────────────────────────────────

def create_lnk(win_user: str, ico_path: Path, vbs_path: Path) -> str:
    """Create Desktop .lnk via PowerShell. Returns the lnk path (Windows style)."""
    # Query actual Desktop path — handles OneDrive redirection
    desk_result = subprocess.run(
        ["powershell.exe", "-Command", "[Environment]::GetFolderPath('Desktop')"],
        capture_output=True, text=True,
    )
    if desk_result.returncode != 0 or not desk_result.stdout.strip():
        raise RuntimeError(f"Could not detect Desktop path:\n{desk_result.stderr}")
    desktop_win = desk_result.stdout.strip()
    lnk_win = desktop_win + "\\BitPredict.lnk"

    # Delete stale shortcut so Windows discards its cached icon for that path
    subprocess.run(
        ["powershell.exe", "-Command",
         f"if (Test-Path '{lnk_win}') {{ Remove-Item '{lnk_win}' -Force }}"],
        capture_output=True,
    )

    # Convert WSL paths to Windows UNC paths
    # /home/apriedkalns/btc_signals → \\wsl$\Ubuntu\home\apriedkalns\btc_signals
    def to_unc(p: Path) -> str:
        return "\\\\wsl$\\Ubuntu" + str(p).replace("/", "\\")

    vbs_unc = to_unc(vbs_path)

    # Copy .ico to a native Windows path — Explorer can't reliably load icons from WSL UNC
    appdata_result = subprocess.run(
        ["powershell.exe", "-Command", "[Environment]::GetFolderPath('LocalApplicationData')"],
        capture_output=True, text=True,
    )
    appdata = appdata_result.stdout.strip()
    win_ico_dir  = appdata + "\\BitPredict"
    win_ico_path = win_ico_dir + "\\bitpredict.ico"
    subprocess.run(
        ["powershell.exe", "-Command",
         f"New-Item -ItemType Directory -Force -Path '{win_ico_dir}' | Out-Null; "
         f"Copy-Item -Force '{to_unc(ico_path)}' '{win_ico_path}'"],
        capture_output=True,
    )
    print(f"  Copied icon to {win_ico_path}")

    ps = f"""
$ws = New-Object -ComObject WScript.Shell
$s = $ws.CreateShortcut('{lnk_win}')
$s.TargetPath = 'wscript.exe'
$s.Arguments = '"{vbs_unc}"'
$s.IconLocation = '{win_ico_path},0'
$s.Description = 'BitPredict - Bitcoin signal app'
$s.WorkingDirectory = '{desktop_win}'
$s.Save()
Start-Sleep -Milliseconds 500
ie4uinit.exe -show
Write-Host "Shortcut created at {lnk_win}"
"""
    result = subprocess.run(
        ["powershell.exe", "-Command", ps],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"PowerShell failed:\n{result.stderr}")
    print(f"  {result.stdout.strip()}")
    return lnk_win


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("BitPredict — Windows Desktop Installer")
    print("=" * 60)

    # Step 1: detect Windows user
    print("\n[1/4] Detecting Windows username...")
    win_user = detect_windows_user()
    print(f"  Windows user: {win_user}")
    print(f"  Desktop: C:\\Users\\{win_user}\\Desktop")

    # Clean up old icon path (forces Windows cache miss on new path)
    if _OLD_ICO.exists():
        _OLD_ICO.unlink()

    # Step 2: generate .ico
    print("\n[2/4] Generating bitpredict2.ico...")
    generate_ico(ICO_PATH)

    # Step 3: write .vbs launcher
    print("\n[3/4] Writing bitpredict.vbs launcher...")
    write_vbs(VBS_PATH)

    # Step 4: create desktop shortcut
    print("\n[4/4] Creating Windows Desktop shortcut...")
    lnk = create_lnk(win_user, ICO_PATH, VBS_PATH)

    print("\n" + "=" * 60)
    print("Done! BitPredict shortcut installed.")
    print(f"\n  Desktop shortcut : {lnk}")
    print(f"  Icon (UNC path)  : \\\\wsl$\\Ubuntu{str(ICO_PATH).replace('/', chr(92))}")
    print(f"  Launcher VBScript: {VBS_PATH}")
    print("\nDouble-click BitPredict.lnk on the Windows Desktop to launch.")
    print("Right-click → Pin to Start or Pin to Taskbar to pin.")
    print("=" * 60)


if __name__ == "__main__":
    main()
