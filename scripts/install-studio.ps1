<#
.SYNOPSIS
    Install Tunehive Studio for the current Windows user, with desktop and Start menu shortcuts.

.DESCRIPTION
    Copies this checkout's code to %LOCALAPPDATA%\Programs\Tunehive, installs the exact
    package versions from uv.lock into its own environment (no admin rights needed), and
    creates "Tunehive Studio" shortcuts with the Tunehive icon. Running it again updates
    the installation; projects, settings and your identity (~\.tunehive) are not touched.

    Needs uv (https://docs.astral.sh/uv/). The first install downloads the Python
    packages (several GB with CUDA PyTorch) unless uv already has them in its cache.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install-studio.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install-studio.ps1 -Uninstall

.NOTES
    The installation records where it came from in app\install.json (the checkout and
    its commit), so Studio's "Check for updates" can compare it with origin/main.
    -SourceRepo names the checkout to record when installing from a temporary copy of
    it (Studio's updater does this).
#>
[CmdletBinding()]
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\Tunehive"),
    [switch]$NoDesktopShortcut,
    [switch]$Uninstall,
    [string]$SourceRepo = ""
)

$ErrorActionPreference = "Stop"
$Source = Split-Path -Parent $PSScriptRoot
$AppDir = Join-Path $InstallDir "app"
$IconFile = Join-Path $InstallDir "tunehive.ico"
$ShortcutName = "Tunehive Studio.lnk"
$Desktop = [Environment]::GetFolderPath("Desktop")
$StartMenu = Join-Path ([Environment]::GetFolderPath("Programs")) "Tunehive"
$Shortcuts = @((Join-Path $Desktop $ShortcutName), (Join-Path $StartMenu $ShortcutName))

function Write-Step([string]$Text) { Write-Host "==> $Text" -ForegroundColor Cyan }

if ($Uninstall) {
    Write-Step "Removing Tunehive Studio"
    foreach ($link in $Shortcuts) { if (Test-Path $link) { Remove-Item $link -Force } }
    if ((Test-Path $StartMenu) -and -not (Get-ChildItem $StartMenu)) { Remove-Item $StartMenu }
    if (Test-Path $InstallDir) { Remove-Item $InstallDir -Recurse -Force }
    Write-Host "Removed. Your projects, settings and ~\.tunehive are unchanged."
    exit 0
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv is needed to install Tunehive. Install it first:" -ForegroundColor Yellow
    Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    Write-Host "Then open a new terminal and run this script again."
    exit 1
}
foreach ($required in @("pyproject.toml", "uv.lock", "src\tunehive")) {
    if (-not (Test-Path (Join-Path $Source $required))) {
        throw "Run this script from a Tunehive checkout: $required is missing in $Source."
    }
}

Write-Step "Copying Tunehive to $AppDir"
New-Item -ItemType Directory -Force $AppDir | Out-Null
$oldSource = Join-Path $AppDir "src"
if (Test-Path $oldSource) { Remove-Item $oldSource -Recurse -Force }
Copy-Item (Join-Path $Source "src") $AppDir -Recurse
foreach ($file in @("pyproject.toml", "uv.lock", "README.md", "LICENSE")) {
    $path = Join-Path $Source $file
    if (Test-Path $path) { Copy-Item $path $AppDir -Force }
}
Get-ChildItem $AppDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

Write-Step "Installing the packages from uv.lock (this can take a while the first time)"
& uv sync --project $AppDir --frozen --no-dev --no-editable --python 3.12
if ($LASTEXITCODE -ne 0) { throw "uv sync failed (exit code $LASTEXITCODE)." }

$Pythonw = Join-Path $AppDir ".venv\Scripts\pythonw.exe"
$Python = Join-Path $AppDir ".venv\Scripts\python.exe"
if (-not (Test-Path $Pythonw)) { throw "The environment has no pythonw.exe: $Pythonw" }

Write-Step "Creating the icon"
Push-Location $InstallDir
try { & $Python -m tunehive.studio.logo } finally { Pop-Location }
if ($LASTEXITCODE -ne 0) { throw "Could not write the icon." }

Write-Step "Creating shortcuts"
New-Item -ItemType Directory -Force $StartMenu | Out-Null
$shell = New-Object -ComObject WScript.Shell
$targets = if ($NoDesktopShortcut) { @($Shortcuts[1]) } else { $Shortcuts }
foreach ($link in $targets) {
    $shortcut = $shell.CreateShortcut($link)
    $shortcut.TargetPath = $Pythonw
    $shortcut.Arguments = "-m tunehive.studio.app"
    $shortcut.WorkingDirectory = [Environment]::GetFolderPath("UserProfile")
    $shortcut.IconLocation = "$IconFile,0"
    $shortcut.Description = "Tunehive Studio: private AI assistants on your own hardware"
    $shortcut.Save()
}

# Studio sets this app ID on its process (tunehive.studio.app.APP_USER_MODEL_ID). The
# taskbar takes the icon from a Start menu shortcut with the same ID: without it, it
# shows a blank icon instead of the Tunehive logo.
$AppUserModelId = "Tunehive.Studio"
Add-Type -Language CSharp -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class TunehiveShortcut
{
    [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
    class CShellLink { }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown),
     Guid("0000010b-0000-0000-C000-000000000046")]
    interface IPersistFile
    {
        void GetClassID(out Guid id);
        [PreserveSig] int IsDirty();
        void Load([MarshalAs(UnmanagedType.LPWStr)] string file, int mode);
        void Save([MarshalAs(UnmanagedType.LPWStr)] string file, bool remember);
        void SaveCompleted([MarshalAs(UnmanagedType.LPWStr)] string file);
        void GetCurFile([MarshalAs(UnmanagedType.LPWStr)] out string file);
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    struct PropertyKey { public Guid fmtid; public uint pid; }

    [StructLayout(LayoutKind.Sequential)]
    struct PropVariant { public ushort vt; ushort r1, r2, r3; public IntPtr value; IntPtr pad; }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown),
     Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")]
    interface IPropertyStore
    {
        void GetCount(out uint count);
        void GetAt(uint index, out PropertyKey key);
        void GetValue(ref PropertyKey key, out PropVariant value);
        void SetValue(ref PropertyKey key, ref PropVariant value);
        void Commit();
    }

    public static void SetAppId(string path, string appId)
    {
        object link = new CShellLink();
        ((IPersistFile)link).Load(path, 2);  // STGM_READWRITE
        var key = new PropertyKey {
            fmtid = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"), pid = 5 };
        var value = new PropVariant { vt = 31, value = Marshal.StringToCoTaskMemUni(appId) };
        try
        {
            var store = (IPropertyStore)link;
            store.SetValue(ref key, ref value);
            store.Commit();
            ((IPersistFile)link).Save(path, true);
        }
        finally { Marshal.FreeCoTaskMem(value.value); }
    }
}
'@
foreach ($link in $targets) { [TunehiveShortcut]::SetAppId($link, $AppUserModelId) }

$version = & $Python -c "import importlib.metadata as m; print(m.version('tunehive'))"

# Where this installation came from, for Studio's "Check for updates".
$repo = if ($SourceRepo) { $SourceRepo } else { $Source }
$commit = $null
if (Get-Command git -ErrorAction SilentlyContinue) {
    $commit = & git -C $Source rev-parse HEAD 2>$null
    if ($LASTEXITCODE -ne 0) { $commit = $null }
}
$installInfo = [ordered]@{
    format_version = 1
    source = $repo
    commit = $commit
    version = $version
    installed_at = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
}
$json = $installInfo | ConvertTo-Json
[IO.File]::WriteAllText((Join-Path $AppDir "install.json"), $json, (New-Object Text.UTF8Encoding $false))
Write-Host ""
Write-Host "Tunehive Studio $version is installed." -ForegroundColor Green
Write-Host "Start it from the desktop or the Start menu: Tunehive Studio."
Write-Host "Command line tools: $(Join-Path $AppDir '.venv\Scripts')"
