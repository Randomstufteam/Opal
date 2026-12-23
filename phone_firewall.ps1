$ErrorActionPreference = 'Stop'
try {
    $name = 'Opal Monitor - local Wi-Fi'
    if (-not (Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -DisplayName $name -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8001 -InterfaceAlias 'Wi-Fi' -RemoteAddress LocalSubnet -Profile Any | Out-Null
    }
    'Firewall rule installed' | Set-Content 'C:\Users\Conno\dev\Opal\logs\phone-access-result.txt'
} catch {
    $_ | Out-String | Set-Content 'C:\Users\Conno\dev\Opal\logs\phone-access-result.txt'
    throw
}
