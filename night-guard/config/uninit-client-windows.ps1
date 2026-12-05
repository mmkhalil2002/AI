#Requires -RunAsAdministrator
$ErrorActionPreference = 'Stop'

Get-NetFirewallRule -PolicyStore PersistentStore |
    Where-Object Name -EQ 'NightGuard-client-TCP' |
    Remove-NetFirewallRule

$shortcutPath = Join-Path ([Environment]::GetFolderPath('Desktop')) 'Night Guard Client.lnk'
Remove-Item -LiteralPath $shortcutPath -Force -ErrorAction SilentlyContinue

Write-Host 'Night Guard client uninitialization complete.'
