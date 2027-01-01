$ErrorActionPreference = 'Stop'
function Show-ClientHelp {
    @'
Night Guard desktop client
Usage: config\client-windows.bat -command
  -install     Install dependencies and configure the desktop client
  -start       Open the client
  -stop        Close the client from this project
  -restart     Close and reopen the client with fresh settings
  -status      Show whether the client is running
  -update      Upgrade client dependencies and refresh setup
  -uninstall   Stop the client and remove setup, keeping files and settings
  -debug       Show current status and recent launch logs
  -help        Print this list without making changes
'@
}

$action = 'help'
if ($args.Count) { $action = $args[0].TrimStart('-').ToLowerInvariant() }
if ($args.Count -gt 1 -or $action -notin @('install','start','stop','restart','status','update','uninstall','debug','help','h','/?')) {
    Show-ClientHelp
    exit 2
}
if ($action -in @('help','h','/?')) { Show-ClientHelp; exit 0 }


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


$root = Split-Path $PSScriptRoot -Parent
$app = Join-Path $root 'python\night_guard_client.py'
$logs = Join-Path $env:LOCALAPPDATA 'NightGuard\logs'
function Get-ClientProcesses($scriptPath) {
    # Match only the exact Python script, never a server or another checkout.
    $pathPattern = [regex]::Escape($scriptPath)
    $pattern = '^(?:"[^"]+"|\S+)\s+(?:-[uB]+\s+)*"?' + $pathPattern + '"?(?:\s|$)'
    Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
        Where-Object { $_.CommandLine -match $pattern }
}


function Stop-Client {
    foreach ($proc in @(Get-ClientProcesses $app)) {
        $process = Get-Process -Id $proc.ProcessId -ErrorAction SilentlyContinue
        if (!$process -or [Math]::Abs(($process.StartTime - $proc.CreationDate).TotalMilliseconds) -ge 1) { continue }
        if (!$process.CloseMainWindow() -or !$process.WaitForExit(5000)) {
            if (!$process.HasExited) { Stop-Process -InputObject $process -Force }
            if (!$process.WaitForExit(5000)) { throw 'Client did not stop.' }
        }
    }
    if (Get-ClientProcesses $app) { throw 'Unable to stop client.' }
    Write-Host 'Client stopped'
}

function Show-ClientStatus {
    $running = @(Get-ClientProcesses $app)
    if ($running.Count) { Write-Host "Client running (PID $($running.ProcessId -join ', '))" }
    else { Write-Host 'Client stopped' }
}

function Start-Client {
    if (Get-ClientProcesses $app) { Show-ClientStatus; return }
    $pythonExe = Find-Python
    if (!$pythonExe) { throw 'Run client-windows.bat -install first.' }
    New-Item -ItemType Directory -Force -Path $logs | Out-Null
    $pythonGui = Join-Path (Split-Path $pythonExe -Parent) 'pythonw.exe'
    if (Test-Path -LiteralPath $pythonGui) { $pythonExe = $pythonGui }
    $process = Start-Process -FilePath $pythonExe -ArgumentList ('-u "' + $app + '"') -WorkingDirectory $root -WindowStyle Normal -PassThru -RedirectStandardOutput "$logs\client.out.log" -RedirectStandardError "$logs\client.err.log"
    if ($process.WaitForExit(1200)) {
        Get-Content "$logs\client.err.log" -Tail 15
        throw 'Client exited during startup.'
    }
    Write-Host "Client started (PID $($process.Id))"
}

switch ($action) {
    'status' { Show-ClientStatus; exit 0 }
    'debug' {
        Show-ClientStatus
        foreach ($stream in 'out','err') {
            $log = "$logs\client.$stream.log"
            if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log -Tail 15 }
        }
        exit 0
    }
    'stop' { Stop-Client; exit 0 }
    'restart' { Stop-Client; Start-Client; exit 0 }
    'start' { Start-Client; exit 0 }
    'uninstall' {
        if (!$isAdministrator) { throw 'Run -uninstall as Administrator to remove the firewall rules.' }
        Stop-Client
        Get-NetFirewallRule -PolicyStore PersistentStore | Where-Object Name -EQ 'NightGuard-client-TCP' | Remove-NetFirewallRule
        $link = Join-Path ([Environment]::GetFolderPath('Desktop')) 'Night Guard Client.lnk'
        if (Test-Path -LiteralPath $link) { Remove-Item -LiteralPath $link -Force }
        Write-Host 'Client setup removed. Files and settings preserved.'
        exit 0
    }
}

if ($action -eq 'install') {
    $drive = (Read-Host 'Destination drive letter (for example C or D)').Trim()
    if ($drive -notmatch '^[A-Za-z]:?$') { throw 'Enter a single drive letter.' }
    $destination = $drive.Substring(0,1) + ':\NightGuard'
    if ($root -ne $destination) {
        foreach ($folder in 'config','python') {
            New-Item -ItemType Directory -Force -Path "$destination\$folder" | Out-Null
        }
        foreach ($file in 'client-windows.bat','client-windows.ps1','generate_requirements.py','firewall.py') {
            Copy-Item -LiteralPath "$PSScriptRoot\$file" -Destination "$destination\config"
        }
        Copy-Item -LiteralPath $app -Destination "$destination\python"
        if (!(Test-Path -LiteralPath "$destination\python\client.env") -and (Test-Path -LiteralPath "$root\python\client.env")) {
            Copy-Item -LiteralPath "$root\python\client.env" -Destination "$destination\python"
        }
        if (!(Test-Path -LiteralPath "$destination\python\.env.firewall")) {
            Copy-Item -LiteralPath "$root\python\.env.firewall" -Destination "$destination\python"
        }
        $root = $destination
    }
}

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

$setupDir = Join-Path $root 'config'
$requirements = Join-Path $root 'requirements-client.txt'
& $pythonExe (Join-Path $setupDir 'generate_requirements.py') client
if ($LASTEXITCODE -ne 0) { throw 'Requirements generation failed.' }
$upgrade = @()
if ($action -eq 'update') { $upgrade = @('--upgrade') }
& $pythonExe -m pip install --user @upgrade -r $requirements
if ($LASTEXITCODE -ne 0) { throw 'Python package installation failed.' }

$envFile = Join-Path $root 'python/client.env'
@'
import sys
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

path = Path(sys.argv[1])
defaults = """SERVER_URL=http://127.0.0.1:14095
# Show 1-4 cameras in order: Front, Back, Left Side, Right Side.
CAMERA_COUNT=2
GUI_TITLE=Night Guard
GUI_WIDTH=880
GUI_HEIGHT=620
WIDTH=480
HEIGHT=320
CONTROL_PANEL_WIDTH=200
"""
try:
    with path.open("x", encoding="utf-8") as config:
        config.write(defaults)
except FileExistsError:
    pass

try:
    settings = dotenv_values(path)
    address = (settings.get("SERVER_URL") or "").strip() or "http://127.0.0.1:14095"
    explicit_scheme = "://" in address
    parsed = urlsplit(address if explicit_scheme else "http://" + address)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Invalid SERVER_URL")
    port = parsed.port
    if port is None:
        port = 14095
    if not 1 <= port <= 65535:
        raise ValueError("Port must be from 1 to 65535")
except (TypeError, ValueError) as exc:
    sys.exit(f"{path.name}: {exc}")
'@ | & $pythonExe - $envFile
if ($LASTEXITCODE -ne 0) { throw 'Invalid application configuration.' }
$ports = @(& $pythonExe (Join-Path $root 'config/firewall.py') ports client)
if ($LASTEXITCODE -ne 0) { throw 'Invalid python/.env.firewall configuration.' }

$rule = @{
    Name = 'NightGuard-client-TCP'
    Enabled = 'True'
    Action = 'Allow'
    Protocol = 'TCP'
    Direction = 'Outbound'
    RemotePort = $ports
    Profile = 'Any'
}
if (!$isAdministrator) {
    Write-Host 'Client setup is running without Administrator privileges. Run setup as Administrator if your network requires an explicit outbound firewall rule.'
} elseif (!$ports.Count) {
    Get-NetFirewallRule -PolicyStore PersistentStore | Where-Object Name -EQ $rule.Name | Remove-NetFirewallRule
} elseif (Get-NetFirewallRule -Name $rule.Name -ErrorAction SilentlyContinue) {
    Set-NetFirewallRule @rule | Out-Null
} else {
    New-NetFirewallRule @rule -DisplayName 'Night Guard client (TCP)' | Out-Null
}

# Create a client-only desktop shortcut for the current user's desktop.
$launcher = Join-Path $setupDir 'client-windows.bat'
$desktop = [Environment]::GetFolderPath('Desktop')
$shortcutPath = Join-Path $desktop 'Night Guard Client.lnk'
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $env:ComSpec
$shortcut.Arguments = '/c ""' + $launcher + '" -start"'
$shortcut.WorkingDirectory = $root
$shortcut.Description = 'Start the Night Guard camera client'
$shortcut.IconLocation = "$pythonExe,0"
$shortcut.WindowStyle = 7
$shortcut.Save()

Write-Host "Night Guard client setup complete (configured TCP ports: $($ports -join ', '))."
Write-Host "Python executable: $pythonExe"
Write-Host "Desktop shortcut: $shortcutPath"
