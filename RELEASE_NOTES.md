## TTS Studio v2.0.0 — Windows & Android

Полный офлайн-релиз студии озвучки текста на CPU (**Piper + Silero**) для ПК и Android.

### Скачать
- **Windows x64:** `TTS_Studio_Setup.exe` (267,4 МБ) — лёгкий установщик Inno Setup 6 (без 16 ГБ моделей, без прав администратора)
  - SHA-256: `C0FB8CD67BBB1BB8BBAA0999C9DD7D94861F22A4DC5B6A323BBCC5775E059152`
- **Android ARM64:** `SileroReaderApp_v2.0_Installer.apk` (5,83 МБ) — единый APK-установщик с мастером настройки Termux + `Silero v5_6_ru.pt`
  - SHA-256: `13845F0A38B0086DF81B16ABC3D7C561599F924CC21B9F4395C5F2207560BC80`

### Новое и ключевое в v2.0.0
#### Windows (`TTS_Studio_Setup.exe`)
- Портативный `.exe` (PyInstaller 6.22.2, `sys.frozen`), чистая установка в `%LOCALAPPDATA%\TTS Studio`.
- Движки **Piper** (187 голосов / 63 языка) и **Silero** (46 моделей / 13 языков) с подкачкой нужных моделей из приложения.
- Ввод из 14+ форматов (`.txt`, `.fb2`, `.epub`, `.zip`, `.docx`, `.pdf`, `.rtf`, `.md`, `.html`, `.srt` и др.), экспорт в `WAV/MP3/OGG/FLAC/M4A/AAC/OPUS` с постобработкой FFmpeg.
- Многоголосовые аудиокниги с экспортом M4B с главами, живая RAM-only караоке-читалка, словарь ударений (`pymorphy3`), аудитор омографов/«ё» и STT (Vosk / Google).

#### Android (`SileroReaderApp_v2.0_Installer.apk`)
- **3-шаговый мастер установки с чистого листа:** Termux GitHub ARM64 → разрешения → Ubuntu `proot-distro` + `torch CPU` + `pymorphy3` + `v5_6_ru.pt`.
- **Автоопределение языка по тексту** (`ru`, `en`, `de`, `es`, `fr`, `ua`, `uz`, `tt`, `xal`) с авто-переключением или предложением скачать отсутствующий пакет прямо из приложения.
- **Полное сохранение состояния:** последняя книга, закладка и все настройки голоса (`speaker`, `sample_rate`, `intensity`, `pitch`, `speed`, `roleMode`, `lang`) в `state.json` + `localStorage`.
- **Bluetooth-наушники и фон:** нативный `MediaForegroundService` с постоянным `AUDIOFOCUS_GAIN`, `STREAM_MUSIC` и `MediaSessionCompat`.
- **Авторазбивка длинных предложений** (устранены HTTP 500 от Silero) и защита от зависания на холодном старте (таймаут 90 с, `--no-open`).

### Чистота релиза
- В бинарниках и исходниках **нет** личных книг, настроек, закладок, словарей и предзагруженных весов моделей.
- На Windows для конвертации в `MP3/M4B/OGG/AAC/OPUS` требуется установленный `FFmpeg` в `PATH`.
