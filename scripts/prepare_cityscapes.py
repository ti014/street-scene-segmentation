"""Extract and validate the local Cityscapes archives.

Download the archives from the official Cityscapes website. This script keeps
extraction deterministic and validates the source tree expected by the pipeline.
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path, PurePosixPath


ARCHIVES = {
    "leftImg8bit_trainvaltest.zip": "leftImg8bit",
    "gtFine_trainvaltest.zip": "gtFine",
}
SPLITS = ("train", "val", "test")


def _normalise_member(name: str) -> PurePosixPath:
    """Return a safe POSIX path for a ZIP member or raise on traversal."""

    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe ZIP member path: {name}")
    return path


def _members_for_root(archive: Path, root: str) -> list[zipfile.ZipInfo]:
    """Validate an archive and return members under its expected root."""

    with zipfile.ZipFile(archive) as zipped:
        members = []
        prefix = f"{root}/"
        for info in zipped.infolist():
            path = _normalise_member(info.filename)
            if info.is_dir():
                continue
            if not path.as_posix().startswith(prefix):
                continue
            members.append(info)
        if not members:
            raise ValueError(
                f"{archive.name} does not contain files under {root}/"
            )
        return members


def validate_archives(data_dir: Path) -> None:
    """Check that both expected archives exist and contain safe members."""

    for archive_name, root in ARCHIVES.items():
        archive = data_dir / archive_name
        if not archive.is_file():
            raise FileNotFoundError(
                f"Missing {archive}. Download {archive_name} from the official Cityscapes website."
            )
        members = _members_for_root(archive, root)
        print(f"[ok] {archive_name}: {len(members)} files under {root}/")


def extract_archive(
    archive: Path, root: str, output_dir: Path, force: bool
) -> tuple[int, int]:
    """Extract one expected root while preventing ZIP path traversal."""

    output_dir.mkdir(parents=True, exist_ok=True)
    output_root = output_dir.resolve()
    extracted = skipped = 0
    prefix = f"{root}/"

    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            member = _normalise_member(info.filename)
            if info.is_dir() or not member.as_posix().startswith(prefix):
                continue

            destination = (output_dir / Path(*member.parts)).resolve()
            try:
                destination.relative_to(output_root)
            except ValueError as exc:
                raise ValueError(f"ZIP member escapes output directory: {info.filename}") from exc

            if destination.exists() and not force:
                skipped += 1
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(info, "r") as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            extracted += 1

    return extracted, skipped


def validate_tree(output_dir: Path) -> None:
    """Validate the canonical Cityscapes tree and image-mask identities."""

    split_counts: dict[str, tuple[int, int]] = {}
    for split in SPLITS:
        image_dir = output_dir / "leftImg8bit" / split
        mask_dir = output_dir / "gtFine" / split
        images = (
            {
                path.relative_to(image_dir).as_posix().removesuffix("_leftImg8bit.png")
                for path in image_dir.rglob("*_leftImg8bit.png")
            }
            if image_dir.is_dir()
            else set()
        )
        masks = (
            {
                path.relative_to(mask_dir).as_posix().removesuffix("_gtFine_labelIds.png")
                for path in mask_dir.rglob("*_gtFine_labelIds.png")
            }
            if mask_dir.is_dir()
            else set()
        )
        image_count = len(images)
        mask_count = len(masks)
        if image_count == 0 or mask_count == 0:
            raise FileNotFoundError(
                f"Expected non-empty split {split}: {image_dir} and {mask_dir}"
            )
        if image_count != mask_count:
            raise ValueError(
                f"Unpaired split {split}: {image_count} images versus {mask_count} masks"
            )
        if images != masks:
            missing = sorted(images - masks)
            orphan = sorted(masks - images)
            raise ValueError(
                f"Unpaired split {split}: image/mask filenames differ "
                f"(missing mask for {missing[:1]}, orphan mask for {orphan[:1]}). "
                "Check the Cityscapes extraction and matching filenames."
            )
        split_counts[split] = (image_count, mask_count)

    for split, (image_count, mask_count) in split_counts.items():
        print(f"[ok] {split}: {image_count} image-mask pairs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing the downloaded ZIP files (default: data)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/cityscapes"),
        help="Canonical extraction directory (default: data/cityscapes)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate archives and an already extracted source tree without extracting",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing extracted files",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_archives(args.data_dir)

    if args.verify_only:
        validate_tree(args.output_dir)
        return

    for archive_name, root in ARCHIVES.items():
        extracted, skipped = extract_archive(
            args.data_dir / archive_name, root, args.output_dir, args.force
        )
        print(f"[ok] {root}: extracted={extracted}, skipped={skipped}")

    validate_tree(args.output_dir)
    print(f"[done] Cityscapes source tree is ready at {args.output_dir}")


if __name__ == "__main__":
    main()
