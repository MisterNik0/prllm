# TabArena. Лист разметки

Я выбрал TabArena, потому что на табличных задачах часто приходится сравнивать модели с разными бюджетами обучения. Мне интересно, как на выводы влияют подбор гиперпараметров, ансамбли и выбор схемы валидации. Для разметки взял утверждения о составе датасетов, протоколе, качестве, времени обучения и проверке альтернативной схемы валидации.

Сначала самостоятельно найти источники по [полной статье](https://arxiv.org/html/2506.16791v4) или в `data/papers/TABARENA_V4.json`. Указанная у claim ссылка ведёт к месту формулировки. Для обоснования нужны результаты, условия эксперимента или таблица. Решение сохранить в `manual.jsonl`, затем открыть ответы моделей.

| ID | Утверждение | ID доказательств | Вердикт и объяснение |
|---|---|---|---|
| tabarena_1 | TabArena’s curation screened 1,053 candidate datasets from 14 earlier benchmarks and retained 51. | | |
| tabarena_2 | The authors evaluate one default and 200 randomly sampled configurations per model, with TabICL and TabDPT evaluated only at their defaults. | | |
| tabarena_3 | In the conventional tuning regime of TabArena-v0.1, CatBoost is ranked first. | | |
| tabarena_4 | On the TabPFNv2-compatible subset, tuned and post-hoc ensembled TabPFNv2 outperforms the AutoGluon reference pipeline. | | |
| tabarena_5 | The reported RealMLP tuning trajectory only overtakes gradient-boosted trees after substantial training time with an ensemble of at least 25 configurations. | | |
| tabarena_6 | In the authors’ holdout-versus-cross-validation comparison, replacing cross-validation with holdout for model selection lowers the estimated performance of all the evaluated models and favors models that already ensemble. | | |

Допустимые вердикты: `warranted` — подтверждается, `overclaimed` — вывод шире результатов, `contradicted` — результаты противоречат, `insufficient` — доказательств недостаточно.

Для каждого ответа обычной LLM и агента записать реальное время проверки и список исправлений. Напарник отдельно сверяет claims со статьёй. Примеры структуры записей лежат в `data/examples/`.
