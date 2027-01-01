$ErrorActionPreference = 'Stop'
function Show-ServerHelp {
    @'
Night Guard - camera and control servers
Usage: config\server-windows.bat -command
  -install     Install dependencies, configure firewall and start both
  -start       Start both background processes
  -stop        Stop both processes from this project
  -restart     Restart both and reread settings
  -status      Show both process states
  -update      Upgrade dependencies and restart both
  -uninstall   Stop both and remove the firewall rules, keep settings
  -debug       Show process states and recent server logs
  -help        Show this list without changing anything
Windows uses simulation for robot control. Run setup/removal as Administrator
to manage the firewall. Logs are under %LOCALAPPDATA%\NightGuard\logs.
'@
}
$action = 'help'
if ($args.Count) { $action = $args[0].TrimStart('-').ToLowerInvariant() }
if ($args.Count -gt 1 -or $action -notin @('install','start','stop','restart','status','update','uninstall','debug','help','h','/?')) {
    Show-ServerHelp
    exit 2
}
if ($action -in @('help','h','/?')) { Show-ServerHelp; exit 0 }

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
$isAdministrator = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

function Find-Python {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $executable = & $launcher.Source -3.12 -c "import sys; print(sys.executable)"
        if ($LASTEXITCODE -eq 0) { return $executable }
    }

    $locations = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe')
        (Join-Path $env:ProgramFiles 'Python312\python.exe')
    )
    foreach ($location in $locations) {
        if (Test-Path -LiteralPath $location -PathType Leaf) { return $location }
    }

    $command = Get-Command python.exe -ErrorAction SilentlyContinue |
        Where-Object Source -NotLike '*\Microsoft\WindowsApps\*'
    if ($command) {
        $executable = & $command.Source -c "import sys; print(sys.executable) if sys.version_info >= (3, 10) else sys.exit(1)"
        if ($LASTEXITCODE -eq 0) { return $executable }
    }
}


function Install-Servers {
$pythonExe = Find-Python
if (!$pythonExe) {
    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if (!$winget) {
        throw 'Install Python 3.12 or Windows App Installer (winget), then rerun setup.'
    }
    & $winget.Source install --id Python.Python.3.12 --exact --scope user --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) { throw 'Python installation failed.' }
    $pythonExe = Find-Python
    if (!$pythonExe) { throw 'Open a new elevated PowerShell session and rerun setup to locate Python.' }
}

$root = Split-Path $PSScriptRoot -Parent
$requirements = Join-Path $root 'requirements-server.txt'
& $pythonExe (Join-Path $PSScriptRoot 'generate_requirements.py') server
if ($LASTEXITCODE -ne 0) { throw 'Requirements generation failed.' }
$upgrade = @()
if ($action -eq 'update') { $upgrade = @('--upgrade') }
& $pythonExe -m pip install --user @upgrade -r $requirements
if ($LASTEXITCODE -ne 0) { throw 'Python package installation failed.' }

$envFile = Join-Path $root 'python/.env.camera'
@'
import sys
from pathlib import Path

from dotenv import dotenv_values

path = Path(sys.argv[1])
defaults = """CAMERA_COUNT=2
FRONT_CAMERA=auto
BACK_CAMERA=auto
LEFT_CAMERA=auto
RIGHT_CAMERA=auto
# Use positive dimensions supported by all enabled cameras, e.g. 640x480 or 1280x720.
# Ubuntu only: set WIDTH=0 and HEIGHT=0 together to select the lowest common resolution.
WIDTH=640
HEIGHT=480
# Requested frame rate: 1-120 FPS. Choose a rate supported by your cameras, e.g. 10, 15, or 30.
FPS=10
# MJPEG (or MJPG) requests compressed capture. AUTO uses automatic format selection.
VIDEO_FORMAT=MJPEG
JPEG_QUALITY=80
SERVER_HOST=127.0.0.1
SERVER_PORT=14095
"""
try:
    with path.open("x", encoding="utf-8") as config:
        config.write(defaults)
except FileExistsError:
    pass

try:
    settings = dotenv_values(path)
    port = int(settings.get("SERVER_PORT", 14095))
    if not 1 <= port <= 65535:
        raise ValueError("Port must be from 1 to 65535")
except (TypeError, ValueError) as exc:
    sys.exit(f"{path.name}: {exc}")
'@ | & $pythonExe - $envFile
if ($LASTEXITCODE -ne 0) { throw 'Invalid application configuration.' }
$ports = @(& $pythonExe (Join-Path $root 'config/firewall.py') ports server)
if ($LASTEXITCODE -ne 0) { throw 'Invalid python/.env.firewall configuration.' }

$rule = @{
    Name = 'NightGuard-server-TCP'
    Enabled = 'True'
    Action = 'Allow'
    Protocol = 'TCP'
    Direction = 'Inbound'
    LocalPort = $ports
    RemoteAddress = 'LocalSubnet'
    Profile = @('Domain', 'Private')
}
if (!$isAdministrator) {
    Write-Host 'Server setup is running without Administrator privileges. Run setup as Administrator to add the inbound firewall rule for LAN clients.'
} elseif (!$ports.Count) {
    Get-NetFirewallRule -PolicyStore PersistentStore | Where-Object Name -EQ $rule.Name | Remove-NetFirewallRule
} elseif (Get-NetFirewallRule -Name $rule.Name -ErrorAction SilentlyContinue) {
    Set-NetFirewallRule @rule | Out-Null
} else {
    New-NetFirewallRule @rule -DisplayName 'Night Guard server (TCP)' | Out-Null
}
Write-Host "Night Guard server setup complete (configured TCP ports: $($ports -join ', '))."
Write-Host "Python executable: $pythonExe"
}

$root = Split-Path $PSScriptRoot -Parent
$logs = Join-Path $env:LOCALAPPDATA 'NightGuard\logs'
$roles = @('control','camera')

function Get-ServerProcesses($scriptPath) {
    # Match only the exact Python script, never a client or another checkout.
    $pathPattern = [regex]::Escape($scriptPath)
    $pattern = '^(?:"[^"]+"|\S+)\s+(?:-[uB]+\s+)*"?' + $pathPattern + '"?(?:\s|$)'
    Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
        Where-Object { $_.CommandLine -match $pattern }
}

function Invoke-Servers($operation) {
    foreach ($role in $roles) {
        $scriptPath = Join-Path $root "python\night_guard_${role}_server.py"
        $running = @(Get-ServerProcesses $scriptPath)
        if ($operation -eq 'stop') {
            foreach ($proc in $running) {
                $process = Get-Process -Id $proc.ProcessId -ErrorAction SilentlyContinue
                if ($process -and [Math]::Abs(($process.StartTime - $proc.CreationDate).TotalMilliseconds) -lt 1) {
                    Stop-Process -InputObject $process -Force
                    if (!$process.WaitForExit(5000)) { throw "Timed out stopping $role" }
                }
            }
            if (Get-ServerProcesses $scriptPath) { throw "Could not stop $role" }
            Write-Host "$role stopped"
            continue
        }
        if ($operation -eq 'start' -and !$running.Count) {
            $running = @(Start-Process -FilePath $pythonExe -ArgumentList ('-u "' + $scriptPath + '"') -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$logs\$role.out.log" -RedirectStandardError "$logs\$role.err.log")
            Start-Sleep -Milliseconds 1200
            if ($running[0].HasExited) {
                Get-Content "$logs\$role.err.log" -Tail 10
                throw "$role failed to start"
            }
            Write-Host "$role started (PID $($running[0].Id))"
        } elseif ($running.Count) {
            Write-Host "$role running (PID $($running.ProcessId -join ', '))"
        } else { Write-Host "$role stopped" }
        if ($operation -eq 'debug') {
            foreach ($stream in 'out','err') {
                $log = "$logs\$role.$stream.log"
                if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log -Tail 15 }
            }
        }
    }
}

if ($action -in @('status','debug','stop')) { Invoke-Servers $action; exit 0 }
if ($action -eq 'uninstall') {
    Invoke-Servers stop
    if (!$isAdministrator) { throw 'Run -uninstall as Administrator to remove the firewall rules.' }
    Get-NetFirewallRule -PolicyStore PersistentStore | Where-Object Name -EQ 'NightGuard-server-TCP' | Remove-NetFirewallRule
    exit 0
}
if ($action -in @('install','update','restart')) { Invoke-Servers stop }
if ($action -in @('install','update')) { Install-Servers }
$pythonExe = Find-Python
if (!$pythonExe) { throw 'Run config\server-windows.bat -install first.' }
& $pythonExe -c "import sys, cv2; from dotenv import dotenv_values; sys.exit(0 if dotenv_values(sys.argv[1]).get('MODE') == 'simulation' else 1)" (Join-Path $root 'python\.env.control')
if ($LASTEXITCODE) { throw 'Check dependencies and set MODE=simulation in python\.env.control on Windows.' }
New-Item -ItemType Directory -Force -Path $logs | Out-Null
Invoke-Servers start
