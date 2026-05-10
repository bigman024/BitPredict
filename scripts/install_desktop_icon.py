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
    from PIL import Image, ImageDraw
except ImportError:
    print("Pillow not installed. Run:  venv/bin/pip install Pillow")
    sys.exit(1)

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
ICO_PATH     = PROJECT_ROOT / "bitpredict.ico"
VBS_PATH     = PROJECT_ROOT / "bitpredict.vbs"

# ── Icon drawing ──────────────────────────────────────────────────────────────

def _draw_btc_symbol(draw: "ImageDraw.ImageDraw", size: int) -> None:
    """Draw white Bitcoin ₿ symbol onto draw (orange circle already present)."""
    s = size
    bg = (247, 147, 26, 255)
    fg = (255, 255, 255, 255)

    stem_x1 = int(s * 0.22)
    stem_x2 = int(s * 0.34)
    draw.rectangle([stem_x1, int(s * 0.15), stem_x2, int(s * 0.85)], fill=fg)

    # Upper bump
    bump_r = int(s * 0.22)
    draw.pieslice(
        [stem_x2 - bump_r, int(s * 0.15),
         stem_x2 + bump_r + int(s * 0.04), int(s * 0.15) + bump_r * 2],
        start=-90, end=90, fill=fg,
    )
    draw.pieslice(
        [stem_x2 - bump_r + int(s * 0.08), int(s * 0.22),
         stem_x2 + bump_r + int(s * 0.04) - int(s * 0.02), int(s * 0.15) + bump_r * 2 - int(s * 0.08)],
        start=-90, end=90, fill=bg,
    )

    # Lower bump
    draw.pieslice(
        [stem_x2 - bump_r, int(s * 0.50) - int(s * 0.02),
         stem_x2 + bump_r + int(s * 0.06), int(s * 0.85)],
        start=-90, end=90, fill=fg,
    )
    draw.pieslice(
        [stem_x2 - bump_r + int(s * 0.08), int(s * 0.50) + int(s * 0.06),
         stem_x2 + bump_r + int(s * 0.06) - int(s * 0.02), int(s * 0.85) - int(s * 0.08)],
        start=-90, end=90, fill=bg,
    )

    # Top and bottom serifs (horizontal bars sticking out)
    sx1, sx2 = int(s * 0.16), int(s * 0.40)
    draw.rectangle([sx1, int(s * 0.12), sx2, int(s * 0.20)], fill=fg)
    draw.rectangle([sx1, int(s * 0.80), sx2, int(s * 0.88)], fill=fg)


def make_btc_icon(size: int) -> "Image.Image":
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([0, 0, size - 1, size - 1], fill=(247, 147, 26, 255))
    _draw_btc_symbol(draw, size)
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

    # Convert WSL paths to Windows UNC paths
    # /home/apriedkalns/btc_signals → \\wsl$\Ubuntu\home\apriedkalns\btc_signals
    def to_unc(p: Path) -> str:
        return "\\\\wsl$\\Ubuntu" + str(p).replace("/", "\\")

    ico_unc = to_unc(ico_path)
    vbs_unc = to_unc(vbs_path)

    ps = f"""
$ws = New-Object -ComObject WScript.Shell
$s = $ws.CreateShortcut('{lnk_win}')
$s.TargetPath = 'wscript.exe'
$s.Arguments = '"{vbs_unc}"'
$s.IconLocation = '{ico_unc},0'
$s.Description = 'BitPredict - Bitcoin signal app'
$s.WorkingDirectory = '{desktop_win}'
$s.Save()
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

    # Step 2: generate .ico
    print("\n[2/4] Generating bitpredict.ico...")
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
