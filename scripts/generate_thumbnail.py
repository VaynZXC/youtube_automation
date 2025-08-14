import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torch


def load_pipeline(base_model: str, device: str | None = None):
	from diffusers import AutoPipelineForText2Image
	if device is None:
		device = "cuda" if torch.cuda.is_available() else "cpu"
	use_fp16 = device == "cuda" and torch.cuda.is_available()
	kwargs = {"use_safetensors": True}
	if use_fp16:
		kwargs.update({"torch_dtype": torch.float16, "variant": "fp16"})
	else:
		kwargs.update({"torch_dtype": torch.float32})
	pipe = AutoPipelineForText2Image.from_pretrained(base_model, **kwargs)
	pipe = pipe.to(device)
	return pipe


def try_load_lora(pipe, lora_path: Path, lora_weight_name: str | None = None, scale: float = 0.8):
	if not lora_path:
		return pipe
	try:
		if lora_weight_name:
			pipe.load_lora_weights(str(lora_path), weight_name=lora_weight_name)
		else:
			pipe.load_lora_weights(str(lora_path))
		pipe.fuse_lora()
	except Exception:
		pass
	return pipe


def render_text(image: Image.Image, title: str, font_path: Path, color: str = "#FFFFFF") -> Image.Image:
	draw = ImageDraw.Draw(image)
	# dynamic font size
	W, H = image.size
	font_size = max(48, int(W * 0.065))
	font = ImageFont.truetype(str(font_path), font_size)
	# outline + shadow for legibility
	text = title.strip()
	# fit into width
	while font.getlength(text) > W * 0.92 and font_size > 20:
		font_size -= 2
		font = ImageFont.truetype(str(font_path), font_size)
	text_w = font.getlength(text)
	text_h = font.size
	x = (W - text_w) / 2
	y = H - text_h - int(H * 0.06)
	for ox, oy in [(-3, -3), (3, -3), (3, 3), (-3, 3), (0, 0)]:
		draw.text((x + ox, y + oy), text, font=font, fill="#000000")
	draw.text((x, y), text, font=font, fill=color)
	return image


def main():
	parser = argparse.ArgumentParser(description="Generate a thumbnail image using SDXL (+optional LoRA)")
	parser.add_argument("--project", type=str, required=True, help="Path to project dir like final/project1")
	parser.add_argument("--title", type=str, default=None, help="Text to place on thumbnail")
	parser.add_argument("--prompt", type=str, default=None, help="Custom generation prompt; default takes from info.txt")
	parser.add_argument("--base", type=str, default="stabilityai/stable-diffusion-xl-base-1.0")
	parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Force device override")
	parser.add_argument("--lora", type=str, default="final/lora/sdxl_dataset_lora")
	parser.add_argument("--vae", type=str, default="madebyollin/sdxl-vae-fp16-fix")
	parser.add_argument("--steps", type=int, default=30)
	parser.add_argument("--scale", type=float, default=6.5)
	parser.add_argument("--seed", type=int, default=123456)
	parser.add_argument("--font", type=str, default="assets/fonts/Impact.ttf")
	args = parser.parse_args()

	project_dir = Path(args.project)
	info_path = project_dir / "info.txt"
	thumb_path = project_dir / "thumbnail.png"
	if not info_path.exists():
		raise SystemExit(f"info.txt not found: {info_path}")

	# Parse info.txt minimal fields
	info = { }
	for line in info_path.read_text(encoding="utf-8").splitlines():
		if ":" in line:
			k, v = line.split(":", 1)
			info[k.strip().lower()] = v.strip()

	prompt = args.prompt or info.get("thumbnail_hook") or info.get("topic") or "dramatic confrontation in a grocery store aisle, cinematic lighting, high detail, vibrant colors, emotional faces"

	device = None if args.device == "auto" else args.device
	pipe = load_pipeline(args.base, device=device)
	# Best-effort load of local LoRA (weights filename may vary)
	lora_dir = Path(args.lora)
	weight_name = None
	if (lora_dir / "pytorch_lora_weights.safetensors").exists():
		weight_name = "pytorch_lora_weights.safetensors"
	pipe = try_load_lora(pipe, lora_dir, weight_name)

	generator = torch.Generator(device=pipe.device).manual_seed(args.seed)
	image = pipe(
		prompt=prompt,
		num_inference_steps=args.steps,
		guidance_scale=args.scale,
		width=1024,
		height=576,
		generator=generator,
	).images[0]

	image = render_text(image, args.title or info.get("thumbnail_highlight") or info.get("thumbnail_hook") or "", Path(args.font))
	thumb_path.parent.mkdir(parents=True, exist_ok=True)
	image.save(thumb_path)
	print(f"Saved thumbnail: {thumb_path}")


if __name__ == "__main__":
	main()
