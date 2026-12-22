# Структура репозитория

- Корень — рабочие точки входа анализа, API, модели, подготовка признаков и обучение. Сохранены исходные имена модулей, на которые ссылаются модели и Docker.
- `experiments/` — воспроизводимые проверки метрик, подготовка размеченных EML и эксперименты с объединением сигналов.
- `artifacts/` — обученные модели и JSON с результатами измерений.
- `reports/` — сводки пакетного анализа.
- `docs/` — описание экспериментов, причин ошибок и соответствия ТЗ.

## Команды проверки

Запускаются из корня репозитория после установки зависимостей и подготовки соответствующих данных.

```powershell
python -m experiments.evaluate_text_models
python -m experiments.compare_mixed_scores
python -m experiments.evaluate_mixed_scores
python -m experiments.prepare_fusion_validation
python -m experiments.evaluate_fusion_threshold
python -m experiments.prepare_labeled_eml
```

Основные точки входа:

```powershell
python analyze_email.py path/to/message.eml
python analyze_batch.py path/to/eml-directory
docker compose up --build -d
```

`main.py`, `html_detector.py`, `text_detector.py`, `train_detector.py` и `download_data.py` — ранние скрипты прототипа. Для текущего анализа используются `analyze_email.py`, `analyze_batch.py`, `run_web.py` и `web_app.py`.
