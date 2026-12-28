#!/bin/zsh
cd "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
  print 'Сначала создайте окружение по README.md. На подготовленном Mac оно уже есть.'
  read -k 1
  exit 1
fi
url=http://127.0.0.1:8512
if lsof -nP -iTCP:8512 -sTCP:LISTEN >/dev/null 2>&1; then
  print 'Порт 8512 занят. Закрой прежний экземпляр приложения и запусти снова.'
  exit 1
fi

.venv/bin/python -m streamlit run app.py \
  --server.address=127.0.0.1 --server.port=8512 --server.headless=true &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for attempt in {1..150}; do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    wait "$server_pid"
    exit $?
  fi
  if curl --silent --fail --max-time 1 "$url/_stcore/health" >/dev/null; then
    open "$url"
    wait "$server_pid"
    exit $?
  fi
  sleep .2
done
print 'Не удалось дождаться запуска. Проверь сообщения Streamlit выше.'
exit 1
