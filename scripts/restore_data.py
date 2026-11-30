"""Restore selected release ZIPs after checking the committed checksums."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ccspeech.data.bundle import SPEECH_BUNDLES, restore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", "training", "text", "taukadial", *sorted(SPEECH_BUNDLES)],
                        help="Default: speech_v4 for release 4; training for earlier releases")
    parser.add_argument("--bundle-dir", type=Path, help="Downloaded ZIP directory (default: artifacts/data_v<release>)")
    parser.add_argument("--data-root", type=Path, default=REPO / "data")
    parser.add_argument("--release", choices=[1, 2, 3, 4], type=int, default=4)
    args = parser.parse_args()
    release = json.loads((REPO / f"configs/data/release_v{args.release}.json").read_text())
    bundle_dir = args.bundle_dir or REPO / f"artifacts/data_v{args.release}"
    selection = args.dataset or ("speech_v4" if args.release == 4 else "training")
    available = {bundle["dataset"] for bundle in release["bundles"]}
    speech = available & SPEECH_BUNDLES
    training = {"text", max(speech, key=lambda name: int(name.removeprefix("speech_v")))} if speech else {"text", "taukadial"}
    wanted = available if selection == "all" else training if selection == "training" else {selection}
    if not wanted <= available:
        raise ValueError(f"Dataset {selection} is unavailable in release v{args.release}")
    selected_bundles = []
    for bundle in release["bundles"]:
        if bundle["dataset"] not in wanted:
            continue
        selected_bundles.append(bundle)
        if Path(bundle["file"]).name != bundle["file"]:
            raise ValueError("Release bundle names must be basenames")
    if not selected_bundles:
        raise ValueError(f"Dataset {selection} is unavailable in release v{args.release}")
    for bundle in selected_bundles:
        restore(bundle_dir / bundle["file"], args.data_root, bundle["sha256"])


if __name__ == "__main__":
    main()
