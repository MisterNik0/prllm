# TabArena в командном проекте

Я выбрал TabArena, потому что на табличных задачах важно понимать, какие настройки приводят к сравнению в пользу одной модели. Из [arXiv v4](https://arxiv.org/abs/2506.16791v4) взял шесть утверждений о составе данных, подборе гиперпараметров и результатах. Полный текст, включая приложения, получается из закреплённого HTML. В нём 728 блоков. Для каждой таблицы остаются строки и границы ячеек. Для проверки места утверждения есть разделы и ссылки на якоря. Точные значения, которые видны только на графике, сверяются по PDF.

## Воспроизведение

```powershell
python scripts/prepare_tabarena.py
python scripts/prepare_robustness.py
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/validate.py --kind input --path data/robustness/inputs.jsonl
```

Команда подготовки устойчивости работает с черновым манифестом и защищает уже сделанные отметки проверяющих. Отдельно подготовлены утверждения `tabarena_1` и `tabarena_2` для командного минимума из восьми оригиналов. Полные тексты и форматированные копии генерируются локально.

Для повторного прогона TabArena выделите строки этой статьи в собственный файл. Пример для PowerShell:

```powershell
Get-Content data/submission/inputs.jsonl -Encoding utf8 | Where-Object { ($_ | ConvertFrom-Json).paper_id -eq 'TABARENA_V4' } | Set-Content data/local/tabarena_inputs.jsonl -Encoding utf8
python run.py --method baseline --input data/local/tabarena_inputs.jsonl --output outputs/tabarena_llm_raw.jsonl
python run.py --method agent --input data/local/tabarena_inputs.jsonl --output outputs/tabarena_agent_raw.jsonl --no-vision
```

Для этой статьи сделан [технический пилот на Qwen 0.5B](experiments/tabarena-0.5b-pilot/report.md), до подключения к командному коду. У него другой размер модели и другая настройка контекста, поэтому его показатели нельзя объединять с показателями D‑GARA на Qwen 3B. Папка пилота содержит все его сырые ответы и трассировки.

## Взаимная проверка

- [Входы TabArena](../data/submission/inputs.jsonl) — строки с `paper_id: TABARENA_V4`. Напарнику сначала показать [статью](https://arxiv.org/pdf/2506.16791v4) и эти формулировки.
- [Сверка D‑GARA](dgara_crosscheck.md) выполнена с помощью Codex по статье до просмотра первоначальных ответов. Шесть записей в формате схемы находятся в [черновике](dgara_reviews_ai.jsonl). После личной проверки свой результат нужно оформить в `data/submission/reviews.jsonl`.
- [Сверка TabArena](tabarena_source_review.md) и выводы по пилоту подготовлены с ИИ и хранятся отдельно. Время человеческой сверки и согласование заполняются по факту.
