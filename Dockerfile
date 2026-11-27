# Базовый образ Python
FROM python:3.12-slim

# Устанавливаем рабочую директорию
WORKDIR /app

# Копируем локальный файл torch и папку wheels
COPY torch-*.whl /app/
COPY wheels /app/wheels

# Устанавливаем torch из локального файла, используя кэш pip и локальные пакеты
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir --no-index --find-links=/app/wheels /app/torch-*.whl

# Копируем requirements.txt
COPY requirements.txt .

# Устанавливаем остальные библиотеки из папки wheels (без интернета)
# Добавлен флаг -v для подробного вывода ошибок
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -v --no-index --find-links=/app/wheels -r requirements.txt

# Копируем остальные файлы проекта
COPY . .

# Команда запуска
CMD ["python", "src/generate.py"]