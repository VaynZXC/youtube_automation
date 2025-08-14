import argparse
from pathlib import Path
import re


def filename_to_caption(filename: str) -> str:
	# Strip extension
	name = Path(filename).stem
	# Remove bracketed video ids like [abc123]
	name = re.sub(r"\[[^\]]+\]", "", name)
	# Replace separators with spaces
	name = re.sub(r"[_-]+", " ", name)
	# Normalize whitespace and quotes
	name = name.replace("“", '"').replace("”", '"').replace("’", "'")
	name = re.sub(r"\s+", " ", name).strip()
	return name


def ensure_sidecar_captions(dataset_dir: Path) -> int:
	created = 0
	for img_path in sorted(dataset_dir.glob("*")):
		if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
			continue
		caption_path = img_path.with_suffix(".txt")
		if caption_path.exists():
			continue
		caption = filename_to_caption(img_path.name)
		caption_path.write_text(caption, encoding="utf-8")
		created += 1
	return created


def main() -> None:
	parser = argparse.ArgumentParser(description="Create sidecar captions (.txt) next to images using filename text")
	parser.add_argument("--dataset", type=str, default="assets/images/dataset", help="Path to images directory")
	args = parser.parse_args()

	dir_path = Path(args.dataset)
	if not dir_path.exists():
		raise SystemExit(f"Dataset directory not found: {dir_path}")

	created = ensure_sidecar_captions(dir_path)
	print(f"Created {created} caption files in {dir_path}")


if __name__ == "__main__":
	main()


