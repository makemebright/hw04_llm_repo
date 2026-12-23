# HW04 · DPO и GRPO на Qwen3.5-0.8B

**Иконников Марк Игоревич · М05-602а**

[Условие задания](https://github.com/Dustin-RS/LLM_MIPT/tree/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw04_dpo_grpo) · [Отчёт](report.md) · [Эксперименты](experiments.csv) · [Кривая GRPO](reward_curve.png) · [Веса v1.0](https://github.com/makemebright/hw04_llm_repo/releases/tag/v1.0)

На 300 задачах dev DPO с β = 0,1 дал на 33 верных числовых ответа больше, чем база, а GRPO — на 21. Для обоих методов взяты одни и те же 500 задач train, по четыре генерации на задачу. Результаты всех моделей получены одним скриптом с одинаковым промптом и жадной генерацией.

| Модель | Точность dev | Число после `####` на тесте | Совпадения в повторе на T4 |
|---|---:|---:|---:|
| [База](test_answers_base.jsonl) | 112/300 · 37,33% | 1 295/1 319 · 98,18% | — |
| [DPO β = 0,1](test_answers_dpo.jsonl) | **145/300 · 48,33%** | 1 266/1 319 · 95,98% | 58/64 · 90,63% |
| [GRPO](test_answers_grpo.jsonl) | 133/300 · 44,33% | 1 285/1 319 · 97,42% | 60/64 · 93,75% |
| [DPO β = 0,5](dev_answers_dpo_beta05.jsonl) | 137/300 · 45,67% | — | — |

Точность на тесте определяет проверяющий по закрытым эталонам. В таблице пропуски чисел в обоих прогонах считаются несовпадениями. Среди исходных ответов с числом совпало 58/59 у DPO и 60/61 у GRPO.

## Быстрый запуск с готовыми адаптерами

Команды выполняются из корня проекта в Linux. Запуск в Kaggle использовал одну Tesla T4, Python 3.13 и PyTorch 2.11.0+cu130. Как в окружении курса, используется CUDA-сборка PyTorch из образа. Нужен доступ к GitHub и Hugging Face. В Colab или Kaggle удобно запускать блоки в ячейках Bash, установив `CUDA_VISIBLE_DEVICES=0` в каждом процессе.

```bash
git clone https://github.com/makemebright/hw04_llm_repo.git
cd hw04_llm_repo
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
python -m pip install -r requirements.txt
python prepare.py
python download_adapters.py
```

`prepare.py` загружает разбиение [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (MIT) из закреплённого коммита курса и проверяет SHA-256. Базовая модель и токенизатор загружаются при первом обращении к [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). Для обучения и оценки используется `AutoModelForCausalLM`.

| Архив в GitHub Releases | Каталог после загрузки |
|---|---|
| [adapter_dpo.zip](https://github.com/makemebright/hw04_llm_repo/releases/download/v1.0/adapter_dpo.zip) | `runs/dpo/adapter` |
| [adapter_grpo.zip](https://github.com/makemebright/hw04_llm_repo/releases/download/v1.0/adapter_grpo.zip) | `runs/grpo/adapter` |

Если архивы уже скачаны, команда `python download_adapters.py --local /path/to/archives` читает их с диска. Скрипт проверяет контрольные суммы и извлекает только `adapter_config.json` и `adapter_model.safetensors`. Адаптер β = 0,5 используется только в абляции на dev.

### Воспроизведение ответов

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output generated/test_answers_base.jsonl
python predict.py --adapter runs/dpo/adapter --input data/test_inputs.jsonl --output generated/test_answers_dpo.jsonl
python predict.py --adapter runs/grpo/adapter --input data/test_inputs.jsonl --output generated/test_answers_grpo.jsonl
```

Для своей подвыборки подставьте JSONL с полями `id` и `question`. Аргумент `--adapter` принимает `none`, путь к LoRA или ID адаптера на Hugging Face. Ключ `--resume` продолжает прерванную генерацию при совпадении входа, весов и настроек. Файлы в корне содержат исходный результат, поэтому новые прогоны пишутся в `generated/`.

Профиль `labels` закреплён в [profile.json](profile.json). Три примера и правило остановки находятся в [compact.py](compact.py). Выключены thinking и сэмплирование, батч 16, до 256 новых токенов. Остановка по EOS или после законченной строки с числом. В поле `text` сохраняется сгенерированный ответ, поле `answer` вычисляет [score.py](score.py) из репозитория курса.

### Проверка сохранённого результата

После `prepare.py` все команды этого блока выполняются без GPU и без адаптеров.

```bash
python audit.py
python score.py --pred dev_answers_dpo.jsonl --ref data/dev.jsonl --base dev_answers_base.jsonl
python score.py --pred dev_answers_grpo.jsonl --ref data/dev.jsonl --base dev_answers_base.jsonl
python paired.py --dev-dir .
python experiments.py
python plot_reward.py --output checks/reward_curve.png
```

`audit.py` сверяет идентификаторы, хеши, извлечение чисел, бюджет, результаты на dev и сводку контрольного повтора. `paired.py` выводит парные сравнения, интервалы и поправку Холма. `experiments.py` пересобирает таблицу в `checks/experiments.csv`. В [evidence/](evidence/) лежат журналы, длины ответов и численные предсказания первого прогона на dev. В [metrics.json](metrics.json) собраны метрики финального прогона и идентификаторы несовпадений при повторе.

### Проверка рассуждений на dev

[Таблица разбора](evidence/dev_reasoning.csv) содержит 110 зачтённых ответов на 89 задачах. На 68 задачах число совпало с эталоном только у одного из адаптеров. Ещё на 21 задаче оба адаптера получили зачёт при ошибке базы. В таблице каждая строка соответствует ответу одной модели. Поля `base_correct` и `other_adapter_correct` показывают, получила ли балл база и получил ли его второй адаптер. Исходные ответы можно найти по `id` в [DPO](dev_answers_dpo.jsonl) и [GRPO](dev_answers_grpo.jsonl).

Разбор выполнен с помощью Codex. «Ошибка» означает неверный решающий шаг без последующего исправления. «Замечание» указывает на пропуск в объяснении или неточность при восстановимом расчёте. «Без замечаний» означает, что при разборе явной ошибки не обнаружено. `audit.py` проверяет состав выборки, считает частоты по этим пометкам, сравнивает модели по группам задач и выводит число шагов GRPO с нулевой нормой градиента. Оценка рассуждений не меняет метрику курса.

### Повтор на T4

Для нового повтора на T4 после загрузки весов выполните следующую команду.

```bash
python recheck.py --regenerate
```

Скрипт выбирает 64 задачи из теста с seed 2604, меняет состав батчей и запускает `predict.py` для двух адаптеров. Результат записывается в `checks/reproduction.json`. Изменение батча и точности вычислений может менять жадное декодирование. Сравнение идёт по числам с допуском функции курса.

## Обучение с нуля и абляция

Используйте отдельную чистую копию проекта с установленными зависимостями и данными после `prepare.py`. В этой копии пропустите загрузку готовых адаптеров, чтобы отделить их от нового обучения. Для возобновления сохраняйте весь каталог `runs/`. Каждый скрипт обучения продолжает последний чекпойнт своего прогона.

```bash
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
python collect.py
python train_dpo.py
python train_grpo.py
python train_dpo.py --beta 0.5 --name dpo_beta05
python plot_reward.py --log runs/grpo/log.json --output generated/reward_curve.png
```

`collect.py` сохраняет 2 000 сэмплов в `runs/samples.jsonl` и по одной паре из каждой смешанной группы в `runs/pairs.jsonl`. Оба прогона DPO используют один банк. В `generations` у абляции отражён размер использованного банка. Время сбора 31,54 мин указано в отчёте отдельно от `train_minutes`. У GRPO генерация входит во время обучения. Точные значения при повторном обучении могут измениться.

### Повтор выбора промпта и оценки на dev

```bash
python pilot.py
python predict.py --adapter none --input data/dev.jsonl --output generated/dev_answers_base.jsonl
for tag in dpo grpo dpo_beta05; do
    python predict.py --adapter "runs/$tag/adapter" --input data/dev.jsonl --output "generated/dev_answers_$tag.jsonl"
done
python paired.py --dev-dir generated
python experiments.py --predictions generated --runs runs --output generated/experiments.csv
```

Пилот сравнивает три варианта на 64 задачах train вне 500 обучающих и примеров. Сначала максимизируется меньшая из двух долей формата адаптеров с насыщением при 63/64, затем сумма верных ответов трёх моделей. При равенстве учитываются доля формата без насыщения и длина. [Оригинальные результаты](evidence/pilot.json) сохранены отдельно. Пилот пишет `pilot/profile.json`, оставляя исходный `profile.json` неизменным. Команды выше воспроизводят оценку с зафиксированным промптом. Чтобы изучить иной выбор, передайте один и тот же `--profile` всем моделям на dev и тесте в новом каталоге.

Для получения тестовых ответов на новых весах повторите команды из раздела «Воспроизведение ответов». Для первичного протокола с одним примером использовались `common.prompt` и `common.generate` с `k=1`. В итоговых файлах все модели используют `compact.generate`.

В подготовке кода, анализе и написании отчёта помогли Claude и OpenAI Codex.
