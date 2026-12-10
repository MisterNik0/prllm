# Черновики для завершения разметки

Георгий подтвердил, что согласен с предложенными вердиктами, ссылками и объяснениями. Время проверки и подтверждение напарника в черновиках ещё не указаны.

Здесь 58 черновых строк для TabArena и D-GARA. Вердикты, ссылки на блоки и объяснения подготовлены для сверки с источником. Пустые поля отмечены `null`. Файлы сдачи в `data/submission/` и `data/robustness/` редактируются только после проверки участниками.

| Файл | Строк | Что нужно заполнить |
|---|---:|---|
| [manual.jsonl](manual.jsonl) | 6 | Самостоятельная разметка TabArena. Сначала сверить [сами утверждения](../../data/submission/inputs.jsonl) и [статью](https://arxiv.org/pdf/2506.16791v4) без подсказок. Потом заполнить свой `annotator_id` и фактическое `human_minutes`. |
| [llm_corrected.jsonl](llm_corrected.jsonl) | 6 | Сверить ответы [обычной Qwen](../../data/submission/llm_raw.jsonl) по TabArena. Указать свой ID в `annotator_id` и `reviewer_id`, фактическое время и итоговый статус. Если меняешь вердикт, обоснование или ссылки, отрази это в `changes_from_raw`. |
| [agent_corrected.jsonl](agent_corrected.jsonl) | 6 | То же для [ответов агента](../../data/submission/agent_raw.jsonl). Изменения уже рассчитаны относительно сырых ответов агента, а не baseline. |
| [reviews.jsonl](reviews.jsonl) | 12 | Ты проверяешь строки `dgara_*`, напарник — `tabarena_*`. После сверки с PDF каждый ставит свой `reviewer_id`, проверяет `author_id` и заполняет `source_checked` и `agreed`. |
| [final_annotations.jsonl](final_annotations.jsonl) | 12 | Согласовать доказательства с напарником, сверить ID участников с `reviews.jsonl` и указать `agreed` при совпадении или `resolved` после разбора разногласия. Вписать фактическое `human_minutes`. |
| [manifest.jsonl](manifest.jsonl) | 16 | Подтвердить эквивалентность каждого варианта и указать `checked_by`. Для вариантов форматирования уже технически проверены текст, порядок и ID блоков, а также границы строк таблиц. |

Для D-GARA в основных файлах уже есть шесть ручных записей и два набора по шесть исправлений. В `manual.jsonl`, `llm_corrected.jsonl` и `agent_corrected.jsonl` допиши свои проверенные шесть строк TabArena. В `reviews.jsonl` и `final_annotations.jsonl` перенеси по 12 проверенных строк, а в `data/robustness/manifest.jsonl` обнови отметки проверки в существующих 16 строках. Одна строка в JSONL соответствует одному примеру.

При сверке обрати внимание на три места:

- `dgara_01`. В тексте восемь приложений. Figure 5 и Table 4 показывают семь. Все источники сходятся на 152 задачах. [D-GARA, стр. 9–10](https://arxiv.org/pdf/2511.16590v1#page=9)
- `tabarena_3`. CatBoost занимает первое место в режиме Tuned, до ансамблирования конфигураций. Агент дал `insufficient`. [TabArena, стр. 7](https://arxiv.org/pdf/2506.16791v4#page=7)
- `tabarena_5`. Утверждение говорит о 25 **или более** конфигурациях. Возражение агента касается результата **ровно на 25**. [TabArena, стр. 8](https://arxiv.org/pdf/2506.16791v4#page=8)

После переноса из корня проекта запусти `python scripts/check_submission.py --data-dir data/submission`. Остальные команды собраны в [чек-листе](../completion_checklist.md).
