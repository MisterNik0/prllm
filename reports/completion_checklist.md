# Перед сдачей

## Воспроизвести файлы статьи

Из корня репозитория запустить команды ниже. Они восстанавливают оба полных корпуса и локальные форматированные копии из зафиксированных источников. Результаты экспериментов, входы и отметки в манифесте уже хранятся в Git.

```powershell
python -m pip install -r requirements.txt
python scripts/prepare_dgara.py --download
python scripts/prepare_tabarena.py
python scripts/prepare_robustness.py --papers-only
python -m unittest discover -s tests -v
```

Если загрузка PDF прервалась, скачайте [D-GARA v1](https://arxiv.org/pdf/2511.16590v1) и выполните `python scripts/prepare_dgara.py --pdf <путь>`. Если недоступна загрузка HTML из скрипта, сохраните [TabArena v4](https://arxiv.org/html/2506.16791v4) в HTML и выполните `python scripts/prepare_tabarena.py --html <путь>`.

## Заполнить записи участников

Для TabArena используйте свой идентификатор участника. Сначала заполните собственную разметку по статье, затем откройте сырые ответы и внесите проверенные исправления. Вводите реальное время по таймеру.

```powershell
python scripts/annotate.py --student student_02 --prefix tabarena_
python scripts/annotate.py --student student_02 --prefix tabarena_ --method llm_corrected
python scripts/annotate.py --student student_02 --prefix tabarena_ --method agent_corrected
```

- В `data/submission/reviews.jsonl` каждый участник записывает свою независимую проверку чужих утверждений. [Пример записи](../data/examples/reviews.jsonl).
- В `data/submission/final_annotations.jsonl` команда вносит по одной согласованной записи на каждый из 12 примеров. [Пример записи](../data/examples/final_annotations.jsonl).
- В `data/robustness/manifest.jsonl` участник, который сверил вариант с оригиналом, проставляет `semantic_equivalence_checked` и `checked_by`. [Пример манифеста](../data/examples/robustness_manifest_complete.example.jsonl).

## Проверить сдачу

```powershell
python scripts/check_submission.py --data-dir data/submission
python scripts/validate.py --kind input --path data/robustness/inputs.jsonl
python scripts/validate.py --kind prediction --path data/robustness/predictions.jsonl --inputs data/robustness/inputs.jsonl
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl --compare data/submission/llm_raw.jsonl --corrected data/submission/agent_corrected.jsonl --compare-corrected data/submission/llm_corrected.jsonl
```

Итоговые показатели перенесите в [общий отчёт](report.md). Для устойчивости используйте [согласованные по настройкам прогоны](experiments/robustness/README.md).
