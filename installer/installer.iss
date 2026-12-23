#define MyAppName "TTS Studio (Piper & Silero CPU)"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "TTS Studio"
#define MyAppExeName "TTS_Studio.exe"

[Setup]
AppId={{8F6C2B51-4A1D-4E8A-9D3E-2B7F9A1C5D40}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\TTS Studio
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
OutputDir=e:\Antigravity\Jarwis\tts_studio_installer\output
OutputBaseFilename=TTS_Studio_Setup
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "e:\Antigravity\Jarwis\tts_studio_installer\dist\TTS_Studio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Dirs]
Name: "{app}\models\piper"; Permissions: users-modify
Name: "{app}\models\silero"; Permissions: users-modify
Name: "{app}\models\vosk"; Permissions: users-modify
Name: "{app}\output"; Permissions: users-modify
Name: "{app}\recordings"; Permissions: users-modify

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
