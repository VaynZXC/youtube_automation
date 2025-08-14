import argparse
from pathlib import Path


def build_command(
	pretrained_model: str,
	dataset_dir: Path,
	output_dir: Path,
	resolution: int = 1024,
	rank: int = 16,
	lr: float = 1e-4,
	batch: int = 2,
	epochs: int = 1,
):
	# Using HuggingFace diffusers example script for SDXL LoRA
	# https://huggingface.co/blog/sdxl_lora_advanced_script
	# Fallback to basic train_text_to_image_lora_sdxl.py if advanced not available
	examples_dir = Path.home() / ".cache" / "hf_diffusers_examples"
	advanced_script = examples_dir / "train_dreambooth_lora_sdxl_advanced.py"
	basic_script = examples_dir / "train_text_to_image_lora_sdxl.py"

	# Prefer advanced; CLI args align closely
	script_path = advanced_script if advanced_script.exists() else basic_script

	# Assemble minimal working command
	cmd = [
		"python",
		str(script_path),
		"--pretrained_model_name_or_path", pretrained_model,
		"--resolution", str(resolution),
		"--train_batch_size", str(batch),
		"--use_8bit_adam",
		"--learning_rate", str(lr),
		"--lr_scheduler", "constant",
		"--lr_warmup_steps", "0",
		"--max_train_epochs", str(epochs),
		"--output_dir", str(output_dir),
		"--checkpointing_steps", "0",
		"--gradient_accumulation_steps", "1",
		"--mixed_precision", "fp16",
		"--enable_xformers_memory_efficient_attention",
		"--allow_tf32",
		"--snr_gamma", "5.0",
		"--rank", str(rank),
	]

	# The dataset argument name differs between scripts; handle both by passing both
	cmd += ["--train_data_dir", str(dataset_dir), "--instance_data_dir", str(dataset_dir)]
	return " ".join(cmd)


def main():
	parser = argparse.ArgumentParser(description="Prepare and print LoRA training command for SDXL")
	parser.add_argument("--dataset", type=str, default="assets/images/dataset")
	parser.add_argument("--output", type=str, default="final/lora/sdxl_dataset_lora")
	parser.add_argument("--base", type=str, default="stabilityai/stable-diffusion-xl-base-1.0")
	parser.add_argument("--rank", type=int, default=16)
	parser.add_argument("--epochs", type=int, default=1)
	parser.add_argument("--batch", type=int, default=2)
	parser.add_argument("--lr", type=float, default=1e-4)
	args = parser.parse_args()

	dataset_dir = Path(args.dataset)
	output_dir = Path(args.output)
	output_dir.mkdir(parents=True, exist_ok=True)

	cmd = build_command(
		pretrained_model=args.base,
		dataset_dir=dataset_dir,
		output_dir=output_dir,
		rank=args.rank,
		epochs=args.epochs,
		batch=args.batch,
		lr=args.lr,
	)
	print(cmd)


if __name__ == "__main__":
	main()


