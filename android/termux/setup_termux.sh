#!/data/data/com.termux/files/usr/bin/bash
set -e

echo "=== 1/4 Установка proot-distro + Ubuntu (для официального PyTorch ARM64 CPU) ==="
pkg install -y proot-distro curl
if [ ! -d "$PREFIX/var/lib/proot-distro/installed-rootfs/ubuntu" ]; then
  proot-distro install ubuntu
fi

echo "=== 2/4 Копирование Silero Live Reader с ПК ==="
mkdir -p ~/silero_reader
cd ~/silero_reader
PC_URL="${PC_URL:-http://192.168.0.186:8765}"
curl -fL "$PC_URL/silero_web_reader.py" -o silero_web_reader.py
curl -fL "$PC_URL/dictionary.json" -o dictionary.json || true

if [ ! -f v5_6_ru.pt ] || [ ! -s v5_6_ru.pt ]; then
  echo "Скачивание модели v5_6_ru.pt (147 МБ)..."
  curl -fL "$PC_URL/v5_6_ru.pt" -o v5_6_ru.pt || curl -fL "https://models.silero.ai/models/tts/ru/v5_6_ru.pt" -o v5_6_ru.pt
fi

echo "=== 3/4 Установка Python + PyTorch CPU внутри Ubuntu ==="
proot-distro login ubuntu --bind "$HOME/silero_reader:/root/silero_reader" -- bash -lc '
  set -e
  apt-get update -y
  DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-pip python3-venv curl
  if [ ! -d /root/silero_venv ]; then
    python3 -m venv /root/silero_venv
  fi
  /root/silero_venv/bin/pip install --upgrade pip
  /root/silero_venv/bin/pip install --no-cache-dir numpy torch --index-url https://download.pytorch.org/whl/cpu
  /root/silero_venv/bin/python -c "import torch; print(\"PyTorch OK:\", torch.__version__)"
'

echo "=== 4/4 Создание ярлыка ~/start_silero.sh ==="
cat > ~/start_silero.sh <<'EOF'
#!/data/data/com.termux/files/usr/bin/bash
termux-wake-lock 2>/dev/null || true
echo "Запуск Silero v5_6_ru... Открой в Chrome: http://127.0.0.1:8080"
proot-distro login ubuntu --bind "$HOME/silero_reader:/root/silero_reader" --bind "/sdcard/Download:/root/Downloads" -- /root/silero_venv/bin/python /root/silero_reader/silero_web_reader.py
EOF
chmod +x ~/start_silero.sh

echo ""
echo "=== ГОТОВО! Запусти: ~/start_silero.sh ==="
