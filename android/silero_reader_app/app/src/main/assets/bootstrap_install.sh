#!/data/data/com.termux/files/usr/bin/bash
set -e
export HOME="/data/data/com.termux/files/home"
export PREFIX="/data/data/com.termux/files/usr"
export TMPDIR="$PREFIX/tmp"
export PATH="$PREFIX/bin:$PATH"

BOOT_DIR="${1:-/sdcard/Download/silero_bootstrap}"

echo "=========================================="
echo "  Silero Live Reader — Автоустановка v2.0"
echo "=========================================="
echo ""

echo "[1/6] Настройка Termux (allow-external-apps)..."
mkdir -p "$HOME/.termux" "$HOME/.shortcuts" "$HOME/silero_reader" "$TMPDIR"
touch "$HOME/.termux/termux.properties"
if ! grep -q '^allow-external-apps *= *true' "$HOME/.termux/termux.properties" 2>/dev/null; then
  printf '\nallow-external-apps = true\n' >> "$HOME/.termux/termux.properties"
fi
termux-reload-settings 2>/dev/null || true

if [ ! -d "$HOME/storage" ]; then
  echo "Запрос доступа к памяти телефона..."
  termux-setup-storage || true
  sleep 2
fi

echo "[2/6] Установка пакетов Termux (proot-distro, curl)..."
pkg update -y || true
pkg install -y proot-distro curl

echo "[3/6] Установка Ubuntu ARM64 (proot-distro)..."
if [ ! -d "$PREFIX/var/lib/proot-distro/installed-rootfs/ubuntu" ]; then
  proot-distro install ubuntu
else
  echo "Ubuntu уже установлен."
fi

echo "[4/6] Копирование скриптов читалки..."
if [ -f "$BOOT_DIR/silero_web_reader.py" ]; then
  cp -f "$BOOT_DIR/silero_web_reader.py" "$HOME/silero_reader/silero_web_reader.py"
fi
if [ -f "$BOOT_DIR/Silero_Reader.sh" ]; then
  cp -f "$BOOT_DIR/Silero_Reader.sh" "$HOME/.shortcuts/Silero_Reader.sh"
  chmod 700 "$HOME/.shortcuts/Silero_Reader.sh"
fi

echo "[5/6] Скачивание модели Silero v5_6_ru.pt (~148 МБ)..."
if [ ! -s "$HOME/silero_reader/v5_6_ru.pt" ]; then
  curl -fL "https://models.silero.ai/models/tts/ru/v5_6_ru.pt" -o "$HOME/silero_reader/v5_6_ru.pt"
else
  echo "Модель v5_6_ru.pt уже скачана."
fi

echo "[6/6] Установка Python, PyTorch CPU и библиотек в Ubuntu..."
proot-distro login ubuntu --bind "$HOME/silero_reader:/root/silero_reader" -- bash -lc '
  set -e
  apt-get update -y
  DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-pip python3-venv curl
  if [ ! -d /root/silero_venv ]; then
    python3 -m venv /root/silero_venv
  fi
  /root/silero_venv/bin/pip install --upgrade pip
  /root/silero_venv/bin/pip install --no-cache-dir numpy torch --index-url https://download.pytorch.org/whl/cpu
  /root/silero_venv/bin/pip install --no-cache-dir pymorphy3 pymorphy3-dicts-ru python-docx
  /root/silero_venv/bin/python -c "import torch; print(\"PyTorch OK:\", torch.__version__)"
'

date > "$HOME/silero_reader/.installed"
echo ""
echo "=== ГОТОВО! Запускаю сервер Silero v5_6_ru... ==="
"$HOME/.shortcuts/Silero_Reader.sh" --no-open &
echo "Можно вернуться в приложение Silero Reader."
sleep 3
