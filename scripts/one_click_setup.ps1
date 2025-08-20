Param(
    [switch]$NoPrefetch
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Write-Info($msg) { Write-Host "[ytstory] $msg" -ForegroundColor Cyan }
function Write-Warn($msg) { Write-Host "[ytstory] $msg" -ForegroundColor Yellow }
function Write-Err($msg)  { Write-Host "[ytstory] $msg" -ForegroundColor Red }

# Move to repo root
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot  = Split-Path -Parent $ScriptDir
Set-Location $RepoRoot

Write-Info 'Start one-click setup'

function Ensure-Winget {
    $script:HAS_WINGET = $false
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        $script:HAS_WINGET = $true
        return
    }
    Write-Warn 'winget not found. Install "App Installer" from Microsoft Store to enable auto-install. Continuing without winget…'
}

function Ensure-Package($id, $name) {
    $exists = & winget list --id $id --accept-source-agreements --accept-package-agreements 2>$null | Out-String
    if ($exists -match [regex]::Escape($id)) {
        Write-Info ('{0} already installed' -f $id)
    } else {
        Write-Info ('Installing {0}' -f $name)
        & winget install --id $id --silent -e --accept-source-agreements --accept-package-agreements | Out-Null
        Write-Info ('{0} installed' -f $name)
    }
}

function Resolve-Exe($name) {
    $cmd = (Get-Command $name -ErrorAction SilentlyContinue)
    if ($cmd) { return $cmd.Source }
    return $null
}

function Install-PythonFromWeb {
    param([string]$Version = '3.11.9')
    try {
        Write-Info ("Downloading Python {0} installer …" -f $Version)
        try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}
        $url = "https://www.python.org/ftp/python/$Version/python-$Version-amd64.exe"
        $tmp = Join-Path $env:TEMP ("python-" + $Version + "-amd64.exe")
        Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing -ErrorAction Stop
        Write-Info 'Installing Python (per-user, adds PATH)…'
        $args = '/quiet InstallAllUsers=0 PrependPath=1 Include_pip=1 Include_test=0 SimpleInstall=1'
        $p = Start-Process -FilePath $tmp -ArgumentList $args -PassThru
        Wait-Proc -Process $p -Activity 'Installing Python'
        try { Remove-Item $tmp -Force -ErrorAction SilentlyContinue } catch {}
    } catch {
        Write-Warn ('Python web install failed: {0}' -f $_)
    }
}

function Test-PyHasVersion($pyLauncher, $ver) {
    try {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $pyLauncher
        # Simpler check: py -3.11 -V and scan stdout
        $psi.Arguments = ("-" + $ver + " -V")
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $p = New-Object System.Diagnostics.Process
        $p.StartInfo = $psi
        [void]$p.Start()
        $out = $p.StandardOutput.ReadToEnd()
        $p.WaitForExit()
        if ($p.ExitCode -ne 0) { return $false }
        return ($out -match "3\.11")
    } catch { return $false }
}

function Find-Python311Exe {
    # 1) PATH
    $pex = Resolve-Exe "python.exe"
    if ($pex) {
        try {
            $v = & $pex -c 'import sys;print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>$null
            if ($LASTEXITCODE -eq 0 -and $v.Trim() -eq '3.11') { return $pex }
        } catch {}
    }
    # 2) Typical per-user install
    $userRoot = Join-Path $env:LOCALAPPDATA 'Programs/Python'
    if (Test-Path $userRoot) {
        $cands = Get-ChildItem -Path $userRoot -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'Python311*' -or $_.Name -like 'Python3*' }
        foreach ($d in $cands) {
            $cand = Join-Path $d.FullName 'python.exe'
            if (Test-Path $cand) { return $cand }
        }
    }
    # 3) Program Files
    foreach ($p in @('C:/Program Files/Python311/python.exe','C:/Python311/python.exe')) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

function Wait-Proc {
    param(
        [Parameter(Mandatory=$true)] [System.Diagnostics.Process] $Process,
        [Parameter(Mandatory=$true)] [string] $Activity,
        [string] $Status = 'working'
    )
    $frames = @('|','/','-','\\')
    $i = 0
    while (-not $Process.HasExited) {
        $frame = $frames[$i % $frames.Count]
        Write-Progress -Activity $Activity -Status ("$Status $frame") -PercentComplete -1
        Start-Sleep -Milliseconds 250
        $i++
    }
    Write-Progress -Activity $Activity -Completed
}

function Start-ProcWithProgress {
    param(
        [Parameter(Mandatory=$true)] [string] $File,
        [Parameter(Mandatory=$true)] $Args,
        [Parameter(Mandatory=$true)] [string] $Activity,
        [string] $Status = 'working'
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $File
    if ($Args -is [Array]) { $psi.Arguments = ($Args -join ' ') } else { $psi.Arguments = [string]$Args }
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()
    Wait-Proc -Process $proc -Activity $Activity -Status $Status
    $out = $proc.StandardOutput.ReadToEnd()
    $err = $proc.StandardError.ReadToEnd()
    return @{ ExitCode = $proc.ExitCode; StdOut = $out; StdErr = $err }
}

function Ensure-FFmpeg {
    $ff = Resolve-Exe "ffmpeg.exe"
    if ($ff) {
        Write-Info ('FFmpeg found: {0}' -f $ff)
        return
    }
    if ($script:HAS_WINGET) {
        Write-Info 'Installing FFmpeg via winget'
        Ensure-Package -id "Gyan.FFmpeg" -name "FFmpeg"
        $ff = Resolve-Exe "ffmpeg.exe"
        if ($ff) { Write-Info ('FFmpeg ready: {0}' -f $ff) } else { Write-Warn 'FFmpeg still not found in PATH' }
    } else {
        Write-Warn 'FFmpeg not found and winget unavailable. Please install FFmpeg manually (add bin to PATH) and rerun.'
    }
}

function Ensure-ImageMagick {
    $magick = Resolve-Exe "magick.exe"
    $convert = $null
    if (-not $magick) {
        if ($script:HAS_WINGET) {
            Write-Info 'Installing ImageMagick via winget'
            Ensure-Package -id "ImageMagick.ImageMagick" -name "ImageMagick"
            $magick = Resolve-Exe "magick.exe"
        } else {
            Write-Warn 'ImageMagick not found and winget unavailable. Will try to locate portable install…'
        }
    }
    if (-not $magick) {
        # Try find both magick.exe (v7) and convert.exe (v6) in common install paths
        $roots = @('C:\\Program Files', 'C:\\Program Files (x86)')
        foreach ($r in $roots) {
            $dirs = @(Get-ChildItem -Path $r -Directory -Filter 'ImageMagick*' -ErrorAction SilentlyContinue)
            foreach ($d in $dirs) {
                $cand1 = Join-Path $d.FullName 'magick.exe'
                $cand2 = Join-Path $d.FullName 'convert.exe'
                if (Test-Path $cand1) { $magick = $cand1; break }
                if (Test-Path $cand2) { $convert = $cand2; break }
                $sub = Get-ChildItem -Path $d.FullName -Include 'magick.exe','convert.exe' -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($sub) { if ($sub.Name -ieq 'magick.exe') { $magick = $sub.FullName } else { $convert = $sub.FullName }; break }
            }
            if ($magick -or $convert) { break }
        }
    }
    $bin = $magick
    if (-not $bin -and $convert) { $bin = $convert }
    if (-not $bin) { Write-Warn 'ImageMagick binary not found. Install it manually from https://imagemagick.org (portable ZIP) and rerun.'; return }
    # Persist and set for current process
    [Environment]::SetEnvironmentVariable('IMAGEMAGICK_BINARY', $bin, 'User')
    $env:IMAGEMAGICK_BINARY = $bin
    Write-Info ('IMAGEMAGICK_BINARY={0}' -f $bin)
}

function Ensure-Ollama {
    $script:ollamaPath = Resolve-Exe "ollama.exe"
    if (-not $script:ollamaPath) {
        if ($script:HAS_WINGET) {
            Write-Info 'Installing Ollama via winget'
            Ensure-Package -id "Ollama.Ollama" -name "Ollama"
            $script:ollamaPath = Resolve-Exe "ollama.exe"
        } else {
            Write-Warn 'Ollama not found and winget unavailable. Install from https://ollama.com (Desktop) and rerun.'
        }
    }
    if ($script:ollamaPath) {
        Write-Info ('Ollama found: {0}' -f $script:ollamaPath)
    } else {
        Write-Warn 'Ollama not found in PATH - install manually and rerun'
    }
}

function Ensure-PipCore($pythonExe) {
    $core = @('moviepy','numpy','soundfile','requests','TTS','openai-whisper')
    # Run pip list via .NET process to avoid PowerShell NativeCommandError on stderr warnings
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $pythonExe
    $psi.Arguments = '-m pip list --format=json --disable-pip-version-check'
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()
    $stdout = $proc.StandardOutput.ReadToEnd()
    $stderr = $proc.StandardError.ReadToEnd()
    $proc.WaitForExit()

    $installed = @()
    try { if ($stdout) { $installed = $stdout | ConvertFrom-Json } } catch { $installed = @() }
    if (-not $installed) { $installed = @() }
    $names = @{}
    foreach ($item in $installed) { $names[$item.name.ToLower()] = $true }
    $missing = @()
    foreach ($pkg in $core) {
        if (-not $names.ContainsKey($pkg.ToLower())) { $missing += $pkg }
    }
    if ($missing.Count -gt 0) {
        Write-Info ('Installing missing pip packages: {0}' -f ($missing -join ', '))
        & $pythonExe -m pip install @missing | Write-Host
    } else {
        Write-Info 'Core pip packages OK'
    }
}

Ensure-Winget

# 1) System deps: FFmpeg, ImageMagick, Ollama (per-user или с правами админа)
Ensure-FFmpeg
Ensure-ImageMagick
Ensure-Ollama

# 2) IMAGEMAGICK_BINARY для moviepy — настроено в Ensure-ImageMagick

# 2.1) Локальный кэш моделей в папке проекта
$cacheDir = Join-Path $RepoRoot ".cache"
New-Item -ItemType Directory -Path $cacheDir -Force | Out-Null
[Environment]::SetEnvironmentVariable("HF_HOME", $cacheDir, "User")
[Environment]::SetEnvironmentVariable("XDG_CACHE_HOME", $cacheDir, "User")
$env:HF_HOME = $cacheDir
$env:XDG_CACHE_HOME = $cacheDir
Write-Info ('HF_HOME -> {0}' -f $cacheDir)
Write-Info ('XDG_CACHE_HOME -> {0}' -f $cacheDir)

# 3) Python env: используем myenv если есть, иначе создаём .venv
$python = Join-Path $RepoRoot "myenv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Warn 'myenv not found - creating .venv and installing dependencies'
    $py = Resolve-Exe "py.exe"
    if (-not (Test-PyHasVersion $py '3.11')) { $py = $null }
    if (-not $py) {
        if ($script:HAS_WINGET) {
            Write-Info 'Installing Python 3.11 via winget'
            Ensure-Package -id "Python.Python.3.11" -name "Python 3.11"
            $py = Resolve-Exe "py.exe"
            if (-not (Test-PyHasVersion $py '3.11')) { $py = $null }
        }
    }
    $python311 = $null
    if (-not $py) {
        Install-PythonFromWeb -Version '3.11.9'
        $py = Resolve-Exe "py.exe"
        if (-not (Test-PyHasVersion $py '3.11')) { $py = $null }
        $python311 = Find-Python311Exe
    }
    if (-not $py -and -not $python311) {
        Write-Err 'No suitable Python 3.11 runtime found. Install Python 3.11 from https://www.python.org/downloads/ and rerun.'
        throw 'python-missing'
    }
    # Prefer py -3.11, otherwise direct python.exe
    if ($py) {
        try { & $py -3.11 -m venv .venv | Out-Null } catch { & $py -m venv .venv | Out-Null }
    } else {
        & $python311 -m venv .venv | Out-Null
    }
    $python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    # Give filesystem some time; on some systems it appears with slight delay
    for ($i=0; $i -lt 10 -and -not (Test-Path $python); $i++) { Start-Sleep -Milliseconds 200 }
    if (-not (Test-Path $python)) {
        # Extra fallback: check typical venv layouts
        $alt = Join-Path $RepoRoot ".venv\bin\python.exe"
        if (Test-Path $alt) { $python = $alt }
    }
    if (-not (Test-Path $python)) {
        Write-Warn ("Virtualenv python not found immediately. Trying to repair venv…")
        # Try recreate with explicit interpreter
        if ($py) { try { Remove-Item -Recurse -Force .venv -ErrorAction SilentlyContinue } catch {} ; & $py -3.11 -m venv .venv | Out-Null }
        elseif ($python311) { try { Remove-Item -Recurse -Force .venv -ErrorAction SilentlyContinue } catch {} ; & $python311 -m venv .venv | Out-Null }
        $python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    }
    if (-not (Test-Path $python)) {
        Write-Err ("Virtualenv python still not found: {0}" -f $python)
        throw 'venv-missing'
    }
    # Upgrade pip (show live output from pip)
    Write-Info 'Upgrading pip…'
    & $python -m pip install -U pip
    if (Test-Path 'requirements.txt') {
        # Pin known-good versions for XTTS compatibility
        Write-Info 'Installing requirements (pinned for XTTS)…'
        & $python -m pip install -r requirements.txt -v --progress-bar=on
    }
    Ensure-PipCore -pythonExe $python
} else {
    Write-Info 'Existing myenv detected'
    Ensure-PipCore -pythonExe $python
}

# 4) Prefetch моделей (XTTS v2 + Whisper small) — только если их ещё нет в кэше
if (-not $NoPrefetch) {
    try {
        $xttsPaths = @(
            (Join-Path $cacheDir 'hub\models--coqui-ai--XTTS-v2'),
            (Join-Path $cacheDir 'huggingface\hub\models--coqui-ai--XTTS-v2')
        )
        $hasXTTS = $false
        foreach ($p in $xttsPaths) { if (Test-Path $p) { $hasXTTS = $true; break } }
        $hasWhisper = Test-Path (Join-Path $cacheDir 'whisper\small.pt')
        if ($hasXTTS -and $hasWhisper) {
            Write-Info 'Models already present - skipping prefetch'
        } else {
            Write-Info 'Prefetch models (may take 1-3 GB and some time)'
            $res = Start-ProcWithProgress -File $python -Args @('scripts/prefetch_models.py','--tts','--whisper') -Activity 'Prefetching models' -Status 'downloading'
        }
    } catch {
        Write-Warn ('Prefetch failed: {0}' -f $_)
    }
}

# 5) Ollama модель LLM
$ollama = Resolve-Exe "ollama.exe"
if ($ollama) {
    try {
        # Check if model already exists to avoid re-pull
        $hasModel = $false
        try {
            & $ollama show llama3.2:3b 1>$null 2>$null
            if ($LASTEXITCODE -eq 0) { $hasModel = $true }
        } catch { $hasModel = $false }
        if (-not $hasModel) {
            Write-Info 'Pulling Ollama model: llama3.2:3b'
            & $ollama pull llama3.2:3b | Write-Host
        } else {
            Write-Info 'Ollama model already present: llama3.2:3b'
        }
    } catch {
        Write-Warn ('Ollama pull failed: {0}' -f $_)
    }
} else {
    Write-Warn 'Ollama not found in PATH - install manually and rerun'
}

Write-Host ''
Write-Info 'Done. Quick test:' 
Write-Host "    myenv\Scripts\python.exe scripts\pipeline_cli.py --test"
Write-Host ""


