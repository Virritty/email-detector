# Структура и команды

- `detector/` — разбор EML, анализ текста и изображений, локальная Qwen.
- `training/` — подготовка данных, обучение и расчёт метрик.
- `web/` — FastAPI, HTML и запуск веб-сервера.
- `artifacts/` — модели и метрики. `reports/` — сводка пакетной обработки.
- `legacy/` — исходники раннего прототипа, сохранённые для справки.

Запускайте команды из корня репозитория. Данные для обучения и тестов хранятся локально в `data/`.

| Команда | Назначение |
|---|---|
| `python -m detector.analyze_email <eml>` | Анализ письма |
| `python -m detector.analyze_batch <directory>` | Пакетный анализ |
| `python -m detector.local_llm <eml>` | Проверка письма локальной Qwen |
| `python -m web.run_web` | Запуск веб-сайта и API |
| `python -m training.import_text_datasets` | Загрузка публичных текстовых наборов |
| `python -m training.split_text_dataset` | Разбиение текстовых данных |
| `python -m training.train_text_model` | Обучение базовой модели текста |
| `python -m training.train_span_model` | Обучение локализации фрагментов |
| `python -m training.train_text_fusion` | Обучение ансамбля |
| `python -m training.ntire_loader --help` | Параметры проверки данных NTIRE |
| `python -m training.extract_image_features --help` | Параметры извлечения признаков |
| `python -m training.train_image_model` | Обучение классификатора изображений |
| `python -m training.check_validation_thresholds` | Проверка порогов |
| `python -m training.evaluate_text_models` | Проверка текста и локализации |
| `python -m training.compare_mixed_scores` | Подбор веса окна предложений |
| `python -m training.evaluate_mixed_scores` | Тест оценки смешанных текстов |
| `python -m training.prepare_fusion_validation` | Подготовка пар текста и изображения |
| `python -m training.evaluate_fusion_threshold` | Проверка совместной оценки |
| `python -m training.build_labeled_eml --help` | Параметры подготовки EML из манифеста |
| `python -m training.prepare_labeled_eml` | Сборка выборки CloseShell_2 |
