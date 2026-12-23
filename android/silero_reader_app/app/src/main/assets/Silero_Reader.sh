#!/data/data/com.termux/files/usr/bin/bash
export HOME="/data/data/com.termux/files/home"
export PREFIX="/data/data/com.termux/files/usr"
export TMPDIR="$PREFIX/tmp"
export PATH="$PREFIX/bin:$PATH"
NO_OPEN=0
if [ "$1" = "--no-open" ]; then
  NO_OPEN=1
fi
mkdir -p "$HOME/silero_reader" "$TMPDIR"
termux-wake-lock 2>/dev/null || true
if ! curl -sf http://127.0.0.1:8080/api/info >/dev/null 2>&1; then
  rm -f "$HOME/silero_reader/server.log"
  nohup proot-distro login ubuntu \
    --bind "$HOME/silero_reader:/root/silero_reader" \
    --bind "/sdcard/Download:/root/Downloads" \
    -- /root/silero_venv/bin/python -u /root/silero_reader/silero_web_reader.py \
    > "$HOME/silero_reader/server.log" 2>&1 < /dev/null &
  for i in $(seq 1 90); do
    curl -sf http://127.0.0.1:8080/api/info >/dev/null 2>&1 && break
    sleep 1
  done
fi
if [ "$NO_OPEN" -eq 0 ]; then
  termux-open-url http://127.0.0.1:8080
fi
