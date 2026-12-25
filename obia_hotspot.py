"""This PC's Windows Mobile Hotspot, for Field Labeling on Wi-Fi networks that keep devices
apart (client or AP isolation: common on home routers and guest networks), and in the field
with no Wi-Fi at all.

Windows' tethering API (Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager)
is reached through a short Windows PowerShell script, so the app needs no WinRT bindings and
no admin rights. Every call blocks for up to a few seconds: run it off the UI thread.

Starting it writes the name, password and band into Windows' own hotspot settings
(Settings > Network & internet > Mobile hotspot), the same ones that page shows.
"""
import json
import os
import secrets
import string
import subprocess
import sys

HOTSPOT_ADDRESS = "192.168.137.1"   # Windows' default address on its own hotspot (Internet Connection Sharing)
BANDS = [("Auto", "Auto"), ("2.4 GHz (older phones)", "TwoPointFourGigahertz"), ("5 GHz", "FiveGigahertz")]

_PS_COMMON = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Networking.Connectivity.NetworkInformation, Windows.Networking.Connectivity, ContentType=WindowsRuntime]
$null = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager, Windows.Networking.NetworkOperators, ContentType=WindowsRuntime]
$ext = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 }
$asOp = $ext | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
$asAct = $ext | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' } | Select-Object -First 1
function Wait-Op($op, [Type]$t) { $task = $asOp.MakeGenericMethod($t).Invoke($null, @($op)); $null = $task.Wait(-1); $task.Result }
function Wait-Act($op) { $task = $asAct.Invoke($null, @($op)); $null = $task.Wait(-1) }
$TM = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager]
$NI = [Windows.Networking.Connectivity.NetworkInformation]
function Get-Manager {
  # The internet connection first; with none (in the field), any connection Windows can share from.
  $profiles = @($NI::GetInternetConnectionProfile()) + @($NI::GetConnectionProfiles() | Where-Object {
      $_.GetNetworkConnectivityLevel() -ne 'None' }) + @($NI::GetConnectionProfiles())
  foreach ($p in $profiles) {
    if ($null -eq $p) { continue }
    try {
      if ($TM::GetTetheringCapabilityFromConnectionProfile($p) -ne 'Enabled') { continue }
      return @{ manager = $TM::CreateFromConnectionProfile($p); profile = $p.ProfileName }
    } catch { }
  }
  return $null
}
function Out-State($m, $extra) {
  $c = $m.manager.GetCurrentAccessPointConfiguration()
  $band = 'Auto'; try { $band = [string]$c.Band } catch { }
  $o = [ordered]@{ ok = $true; supported = $true; state = [string]$m.manager.TetheringOperationalState;
                   ssid = $c.Ssid; passphrase = $c.Passphrase; band = $band;
                   clients = $m.manager.ClientCount; max_clients = $m.manager.MaxClientCount; profile = $m.profile }
  if ($extra) { foreach ($k in $extra.Keys) { $o[$k] = $extra[$k] } }
  $o | ConvertTo-Json -Compress
}
"""

_PS_STATUS = r"""
$m = Get-Manager
if ($null -eq $m) { @{ ok = $true; supported = $false; state = 'Unavailable' } | ConvertTo-Json -Compress; exit }
Out-State $m $null
"""

_PS_START = r"""
$m = Get-Manager
if ($null -eq $m) { @{ ok = $false; supported = $false; error = 'This PC cannot run a Windows hotspot (no Wi-Fi adapter that supports it, or Wi-Fi is turned off).' } | ConvertTo-Json -Compress; exit }
$c = $m.manager.GetCurrentAccessPointConfiguration()
$c.Ssid = $env:LC_HS_SSID
$c.Passphrase = $env:LC_HS_PASS
if ($env:LC_HS_BAND -and $env:LC_HS_BAND -ne 'Auto') {
  try {
    $b = [Windows.Networking.NetworkOperators.TetheringWiFiBand]::($env:LC_HS_BAND)
    if ($c.IsBandSupported($b)) { $c.Band = $b }
  } catch { }
} else { try { $c.Band = [Windows.Networking.NetworkOperators.TetheringWiFiBand]::Auto } catch { } }
Wait-Act ($m.manager.ConfigureAccessPointAsync($c))
if ([string]$m.manager.TetheringOperationalState -ne 'On') {
  $r = Wait-Op ($m.manager.StartTetheringAsync()) ([Windows.Networking.NetworkOperators.NetworkOperatorTetheringOperationResult])
  if ([string]$r.Status -ne 'Success') {
    @{ ok = $false; supported = $true; error = ('Windows could not start the hotspot: ' + [string]$r.Status + ' ' + [string]$r.AdditionalErrorMessage).Trim() } | ConvertTo-Json -Compress; exit
  }
}
Out-State $m $null
"""

_PS_STOP = r"""
$m = Get-Manager
if ($null -eq $m) { @{ ok = $true; supported = $false; state = 'Unavailable' } | ConvertTo-Json -Compress; exit }
if ([string]$m.manager.TetheringOperationalState -ne 'Off') {
  $r = Wait-Op ($m.manager.StopTetheringAsync()) ([Windows.Networking.NetworkOperators.NetworkOperatorTetheringOperationResult])
}
Out-State $m $null
"""


class HotspotError(Exception):
    pass


def _run(script, env_extra=None, timeout=40):
    """ Runs a tethering script and returns its JSON answer as a dict. """
    if sys.platform != "win32":
        return {"ok": True, "supported": False, "state": "Unavailable"}
    env = dict(os.environ)
    env.update(env_extra or {})
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                            "-Command", _PS_COMMON + script],
                           capture_output=True, text=True, timeout=timeout, env=env, creationflags=flags)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise HotspotError(f"Could not reach Windows' hotspot settings ({e}).")
    out = (p.stdout or "").strip().splitlines()
    for line in reversed(out):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    err = (p.stderr or "").strip().splitlines()
    raise HotspotError("Windows' hotspot settings did not answer" + (f": {err[0]}" if err else "."))


def status():
    """ {'supported', 'state' ('On', 'Off', 'InTransition', 'Unavailable'), 'ssid', 'passphrase',
    'band', 'clients', 'max_clients'} """
    return _run(_PS_STATUS)


def check_settings(ssid, passphrase):
    """ The reason Windows would refuse this name and password, or None. """
    if not ssid.strip():
        return "Give the hotspot a name."
    if len(ssid.encode("utf-8")) > 32:
        return "The hotspot name can be at most 32 characters."
    if not 8 <= len(passphrase) <= 63 or not all(32 <= ord(ch) < 127 for ch in passphrase):
        return "The password needs 8 to 63 characters: letters, digits and plain symbols."
    return None


def start(ssid, passphrase, band="Auto"):
    """ Sets the hotspot's name, password and band, and turns it on. Returns status(). """
    problem = check_settings(ssid, passphrase)
    if problem:
        raise HotspotError(problem)
    r = _run(_PS_START, {"LC_HS_SSID": ssid, "LC_HS_PASS": passphrase, "LC_HS_BAND": band or "Auto"})
    if not r.get("ok"):
        raise HotspotError(r.get("error") or "Windows could not start the hotspot.")
    return r


def stop():
    return _run(_PS_STOP)


def firewall_rule_exists(program):
    """ Whether Windows Firewall has any inbound rule (Allow or Block) for this program, so
    Windows would not ask about it again. Reading rules needs no admin rights. When the check
    itself fails, answers False (the prompt then shows, which does no harm). """
    if sys.platform != "win32":
        return True
    script = ("$p = $env:LC_FW_PROGRAM; "
              "$hit = Get-NetFirewallApplicationFilter -EA SilentlyContinue | Where-Object { $_.Program -eq $p } | "
              "Get-NetFirewallRule -EA SilentlyContinue | Where-Object { $_.Direction -eq 'Inbound' } | Select-Object -First 1; "
              "if ($hit) { 'yes' } else { 'no' }")
    try:
        p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                           capture_output=True, text=True, timeout=30,
                           env=dict(os.environ, LC_FW_PROGRAM=os.path.abspath(program)),
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return (p.stdout or "").strip().endswith("yes")
    except (OSError, subprocess.TimeoutExpired):
        return False


def default_ssid():
    return "LiteClassify-" + "".join(secrets.choice(string.digits) for _ in range(4))


def default_passphrase():
    # No look-alike characters (0/O, 1/l/I): helpers type it when a phone cannot scan the QR.
    alphabet = "abcdefghjkmnpqrstuvwxyz23456789"
    return "".join(secrets.choice(alphabet) for _ in range(10))


def wifi_qr_text(ssid, passphrase):
    """ The Wi-Fi join code phone cameras read (Android 10+, iOS 11+): WIFI:T:WPA;S:..;P:..;; """
    def esc(s):
        for ch in "\\;,:\"":
            s = s.replace(ch, "\\" + ch)
        return s
    return f"WIFI:T:WPA;S:{esc(ssid)};P:{esc(passphrase)};;"
