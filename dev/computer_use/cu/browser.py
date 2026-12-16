"""The agent's browser: Chrome for Testing, in profiles of its own.

Not Edge: on a Mac signed in to Microsoft single sign-on, Edge signs every new
profile into the user's Microsoft account and syncs its autofill and
passwords, so an agent could fill the user's own details into a page. Chrome
for Testing has no implicit sign-in; on top of that each profile starts with
sync, autofill and password saving off, and a mock keychain, so it never
reads the user's.

Download it with: python -m cu.browser install
"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / ".browser" / "chrome-mac-arm64" / "Google Chrome for Testing.app"
BINARY = APP / "Contents" / "MacOS" / "Google Chrome for Testing"
OWNER = "Google Chrome for Testing"  # its windows' owner name
VERSIONS = ("https://googlechromelabs.github.io/chrome-for-testing/"
            "last-known-good-versions-with-downloads.json")

PREFERENCES = {
    "autofill": {"enabled": False, "profile_enabled": False, "credit_card_enabled": False},
    "credentials_enable_service": False,
    "profile": {"password_manager_enabled": False},
    "signin": {"allowed": False, "allowed_on_next_startup": False},
    "translate": {"enabled": False},
    "browser": {"has_seen_welcome_page": True},
}
FLAGS = ["--no-first-run", "--no-default-browser-check", "--disable-sync", "--use-mock-keychain",
         "--password-store=basic", "--disable-features=Translate,AutofillServerCommunication",
         "--disable-background-networking"]


def prepare(profile: Path) -> None:
    """A profile whose preferences turn off sign-in, sync, autofill and passwords."""
    default = profile / "Default"
    default.mkdir(parents=True, exist_ok=True)
    path = default / "Preferences"
    prefs = json.loads(path.read_text()) if path.exists() else {}
    for key, value in PREFERENCES.items():
        if isinstance(value, dict):
            prefs.setdefault(key, {}).update(value)
        else:
            prefs[key] = value
    path.write_text(json.dumps(prefs))


def launch(url: str, profile: Path, *, incognito: bool = False, devtools: int | None = None,
           app: bool = False, position=(120, 70), size=(1280, 860), wait: float = 4) -> None:
    prepare(profile)
    args = [str(BINARY), f"--user-data-dir={profile}", *FLAGS,
            f"--window-position={position[0]},{position[1]}", f"--window-size={size[0]},{size[1]}"]
    if incognito:
        args.append("--incognito")
    if devtools:
        args.append(f"--remote-debugging-port={devtools}")
    args.append(f"--app={url}" if app else url)
    subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    time.sleep(wait)


def headless_screenshot(url: str, profile: Path, path: Path, width: int, height: int) -> None:
    prepare(profile)
    subprocess.run([str(BINARY), "--headless=new", f"--user-data-dir={profile}", *FLAGS,
                    "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size={width},{height}", "--virtual-time-budget=3000",
                    f"--screenshot={path}", url], capture_output=True, timeout=60, check=True)


def pids(profile: Path) -> set[int]:
    out = subprocess.run(["pgrep", "-f", f"user-data-dir={profile}"], capture_output=True,
                         text=True).stdout.split()
    return {int(p) for p in out}


def close(profile: Path) -> None:
    for pid in pids(profile):
        subprocess.run(["kill", str(pid)], capture_output=True)
    time.sleep(0.5)


def install() -> None:
    with urllib.request.urlopen(VERSIONS, timeout=30) as r:
        stable = json.load(r)["channels"]["Stable"]
    url = next(d["url"] for d in stable["downloads"]["chrome"] if d["platform"] == "mac-arm64")
    print(f"Chrome for Testing {stable['version']}: {url}")
    target = ROOT / ".browser"
    target.mkdir(exist_ok=True)
    archive = target / "chrome.zip"
    urllib.request.urlretrieve(url, archive)
    # ditto keeps the app's symlinks and modes, which zipfile would lose.
    subprocess.run(["ditto", "-x", "-k", str(archive), str(target)], check=True)
    archive.unlink()


if __name__ == "__main__" and sys.argv[1:] == ["install"]:
    install()
