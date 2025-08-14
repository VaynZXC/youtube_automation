@echo off
setlocal ENABLEDELAYEDEXPANSION

REM Ensure venv is activated by caller if desired
python -m pip install --upgrade pip | cat
pip install -r requirements.txt --upgrade --no-input | cat

REM Prepare captions
python scripts/caption_dataset.py --dataset assets/images/dataset | cat

REM Fetch diffusers examples if missing
set EXDIR=%USERPROFILE%\.cache\hf_diffusers_examples
if not exist %EXDIR% mkdir %EXDIR%
curl -L -o %EXDIR%\train_text_to_image_lora_sdxl.py https://raw.githubusercontent.com/huggingface/diffusers/main/examples/text_to_image/train_text_to_image_lora_sdxl.py | cat
curl -L -o %EXDIR%\train_dreambooth_lora_sdxl_advanced.py https://raw.githubusercontent.com/huggingface/diffusers/main/examples/advanced_diffusion_training/train_dreambooth_lora_sdxl_advanced.py | cat

REM Print training command
python scripts/train_lora_sdxl.py --dataset assets/images/dataset --output final/lora/sdxl_dataset_lora --epochs 1 --batch 2 --rank 16 > %EXDIR%\_last_cmd.txt
set /p TRAIN_CMD=<%EXDIR%\_last_cmd.txt
echo %TRAIN_CMD% | cat

REM Run training (can be long). Remove "start /b" to run attached.
start /b cmd /c %TRAIN_CMD%

REM Generate thumb immediately using base or LoRA if already saved
python scripts/generate_thumbnail.py --project final/project1

echo Done bootstrap. Thumbnail attempted. LoRA training continues in background.
endlocal

