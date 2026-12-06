; Inno Setup 6 script for the LANlisten installer
#define MyAppName "LANlisten"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "LANlisten"
#define MyAppExeName "LANlisten.exe"

[Setup]
AppId={{8F3C1A62-5B7E-4C0D-9A24-1E6B7C3D5A90}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest

ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=installer
OutputBaseFilename=LANlisten-Setup-{#MyAppVersion}
SetupIconFile=assets\LANlisten.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
WizardStyle=modern
Compression=lzma2/fast
SolidCompression=yes
LZMAUseSeparateProcess=yes
; The payload is far larger than the 4.2 GB single-file limit, so the installer is
; split into setup.exe + xxx-1.bin ... which must be shipped in the same folder.
DiskSpanning=yes
DiskSliceSize=4200000000

[Languages]
Name: "chinesesimp"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务:"; Flags: checkedonce
Name: "autostart"; Description: "开机自动启动 LANlisten"; GroupDescription: "附加任务:"; Flags: unchecked

[Files]
Source: "dist\LANlisten\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

; Documentation shipped next to the executable. Every entry is optional at
; compile time (skipifsourcedoesntexist) so a checkout without the translated or
; security documents still builds; the files are picked up as soon as they exist.
Source: "LICENSE"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "README.md"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "README.zh-CN.md"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "PRIVACY.md"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "PRIVACY.zh-CN.md"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "SECURITY.md"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

; License texts for the bundled LGPL components (pystray, libsndfile). Optional:
; see THIRD_PARTY_NOTICES.md, "Before release".
Source: "licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\使用说明"; Filename: "{app}\README.md"
Name: "{group}\卸载 {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "LANlisten"; ValueData: """{app}\{#MyAppExeName}"""; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "立即运行 {#MyAppName}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Only the program directory is removed; transcripts live in %APPDATA%\LANlisten
; and are deliberately kept on uninstall.
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\cuda"
Type: filesandordirs; Name: "{app}\models"
