
---

# NaviLake: Co-pilot для оптимизации SQL и Lakehouse

NaviLake — это промышленный LLM-оркестратор для автоматической оптимизации DDL и рабочих нагрузок SQL в средах Lakehouse. Сервис сочетает в себе надежный асинхронный пайплайн (FastAPI → Celery → Redis) и интеллектуальные процессинговые механизмы на основе Large Language Models.

---

## Ключевые возможности

*   **Автоматический анализ и оптимизация**: Нормализация DDL, анализ рабочей нагрузки с учетом частоты выполнения запросов, генерация рекомендаций по оптимизации схемы и запросов.
*   **Надежная оркестрация LLM**: Многошаговые сценарии с повторными попытками, пост-валидацией и гарантией связности исходных данных и результата.
*   **Производительность и масштабируемость**: Асинхронный пайплайн, где FastAPI принимает запросы, Celery-воркеры обрабатывают задачи параллельно, а Redis хранит состояние и результаты.
*   **Гибкость и расширяемость**: Поддержка различных LLM-провайдеров и детерминированный `stub`-режим для оффлайн-тестирования. Возможность тонкой настройки LLM и ее параметров для каждого шага сценария.
*   **Полная наблюдаемость**: Структурированное логирование (Structlog), детальная трассировка всех промптов и ответов LLM (в `var/llm-traces`), контроль архитектурных слоев через Import Linter.
*   **Готовность к промышленной эксплуатации**: Полная контейнеризация, Makefile для автоматизации, готовые конфигурации Nginx с HTTPS и basic-auth.

---

## Архитектура

```mermaid
flowchart LR
    Client[Client / Integration] -->|REST| FastAPI[FastAPI API]
    FastAPI -->|Persist task| Redis[(Redis Task Store)]
    FastAPI -->|Enqueue| CeleryBroker[(Celery Broker/Backend)]
    CeleryBroker --> Worker[Celery Worker]
    Worker -->|Prompt orchestration| LLM[LLM Provider]
    Worker -->|Optional diagnostics| Trino[(Trino Catalog)]
    Worker -->|Traces| TraceStore[(LLM Trace Files)]
    Worker --> CeleryBroker
    CeleryBroker --> FastAPI
    Redis --> FastAPI
```

**Архитектурные слои (Clean Architecture):**
`navilake.core` → `navilake.domain` → `navilake.application` → `navilake.infrastructure` → `navilake.api` / `navilake.workers`. Целостность контрактов проверяется `importlinter.ini`.

**Технологический стек:** Python 3.11, FastAPI, Pydantic v2, Celery 5, Redis 7, Trino DB-API, sqlglot, Structlog, Tenacity, Poetry, Docker.

---

## Процесс выполнения задачи

1.  **Запрос**: Клиент отправляет `POST /new` с данными для оптимизации (`OptimizationInput`: JDBC URL, DDL, рабочая нагрузка).
2.  **Валидация и сохранение**: FastAPI валидирует ввод через Pydantic, определяет `<catalog>.<schema>`, сохраняет задачу в `RedisTaskRepository`.
3.  **Постановка в очередь**: `ScheduleOptimizationJobUseCase` публикует задачу в Celery (`navilake.workers.tasks.optimize_job`) и возвращает клиенту UUID задачи.
4.  **Обработка воркером**: Воркер инициализирует `PromptedLLMProvider`, рендерит промпты на основе шаблонов (`PromptBuilder`) и выбирает профиль LLM.
5.  **Выполнение сценария**: `DefaultOptimizationScenario` выполняет шаги сценария (предобработка, вызов LLM, постобработка). Ответ LLM парсится (`LLMResponseParser`) и валидируется (`OptimizationOutputValidator`).
6.  **Возврат результата**: Результат сериализуется и сохраняется в бэкенд Celery. Клиент может запросить статус и результат через соответствующие эндпоинты FastAPI.
7.  **Трассировка**: Если трассировка включена, все промпты, ответы LLM и итоговые результаты сохраняются в `var/llm-traces`.

---

## API

| Метод | Путь | Описание |
| :--- | :--- | :--- |
| `POST` | `/new` | Создать новую задачу оптимизации. Возвращает `{ "taskid": "<uuid>" }`. |
| `GET` | `/status?task_id=<uuid>` | Получить статус задачи (`RUNNING`, `DONE`, `FAILED`, `UNKNOWN`). |
| `GET` | `/getresult?task_id=<uuid>` | Получить финальный `OptimizationOutput`. |
| `GET` | `/docs` | Интерактивная документация Swagger UI. |

### Пример запроса

```bash
curl -X POST "http://localhost:8080/new" \
  -H "Content-Type: application/json" \
  -d '{
        "url": "jdbc://catalog.example/hive?user=data&password=secret",
        "ddl": [
          {"statement": "CREATE TABLE lake.analytics.orders (order_id BIGINT, amount DOUBLE)"}
        ],
        "queries": [
          {
            "queryid": "00000000-0000-0000-0000-000000000001",
            "query": "SELECT order_id, amount FROM lake.analytics.orders WHERE amount > 1000",
            "runquantity": 42
          }
        ]
      }'
```

### Пример ответа

```json
{
  "ddl": [
    {"statement": "CREATE SCHEMA IF NOT EXISTS lake.optimized"},
    {"statement": "CREATE TABLE lake.optimized.orders_opt (order_id BIGINT, amount DOUBLE)"}
  ],
  "migrations": [
    {"statement": "INSERT INTO lake.optimized.orders_opt SELECT order_id, amount FROM lake.analytics.orders"}
  ],
  "queries": [
    {
      "queryid": "00000000-0000-0000-0000-000000000001",
      "query": "SELECT order_id, amount FROM lake.optimized.orders_opt WHERE amount > 1000"
    }
  ]
}
```

---

## Установка и запуск

### Вариант 1: Docker Compose (рекомендуется для демо)

```bash
git clone https://github.com/shurper/navilake-lct
cd navilake-lct
cp .env_example .env
make docker-up  # Собирает образы и запускает stack (api, worker, redis)
```
*   FastAPI будет доступен на `http://localhost:8080`.
*   Остановка: `make docker-down`.

### Вариант 2: Локальная разработка

```bash
poetry env use 3.11
poetry install
poetry run pre-commit install

# Запуск Redis
podman run -d --name navilake-redis -p 6379:6379 redis:7-alpine

# Запуск сервисов
make run-api     # http://localhost:8080/docs
make run-worker  # Celery worker
```
*   Для удобства можно использовать скрипт-обертку `scripts/dev_up.sh`.

### Конфигурация для Production

*   Используйте скрипт `scripts/setup_nginx_with_tls.sh` для развертывания Nginx с HTTPS (Let’s Encrypt) и basic-auth.
*   Все параметры системы (брокер, TTL, лимиты LLM) настраиваются через переменные в `.env`-файле.

---

## Конфигурация

Основные настройки задаются через переменные окружения (см. полный список в `.env_example`):

```env
# Режим работы (dev/prod)
APP_ENV=dev

# Брокер и бэкенд для Celery
REDIS_URL=redis://localhost:6379/0
CELERY_BROKER_URL=${REDIS_URL}
CELERY_RESULT_BACKEND=${REDIS_URL}

# Настройки LLM
LLM_PROVIDER=stub  # stub, openai, etc.
OPENAI_API_KEY=your_key_here
LLM_MAX_INPUT_TOKENS=80000
LLM_RESPONSE_MAX_TOKENS=32000

LLM_DISPATCH_PROFILES=config/llm/dispatch_profiles.json
LLM_SCENARIO_STEP_PROFILES=config/llm/scenario_steps.json

# Трассировка
LLM_TRACE_ENABLED=1
LLM_TRACE_DIR=var/llm-traces
```

### Управление LLM: Профили и шаги сценария

*   **Профили диспетчеров** (`config/llm/dispatch_profiles.json`): Определяют параметры (модель, температура, лимиты токенов) для каждого LLM-провайдера. Позволяют гибко настраивать и переиспользовать конфигурации моделей.
*   **Шаги сценария** (`config/llm/scenario_steps.json`): Позволяют назначить каждому шагу процесса оптимизации свой LLM-профиль, шаблон промпта и параметры. Это позволяет, например, использовать быструю модель для первичного анализа и мощную — для финальной проверки.

Файл `config/llm/dispatch_profiles.json` описывает параметры вызова для каждого внешнего провайдера. Ключ профиля указывается в `LLM_DISPATCH_PROFILES` и может быть переопределён в своих окружениях.

```json
{
  "sql_optimizer": {
    "model": "sql-optimizer-model",
    "temperature": 0.2,
    "max_tokens": 8000
  },
  "sql_checker": {
    "model": "sql-checker-model",
    "temperature": 0.0
  }
}
```

- Значение `profile` подхватывается сценариями (см. ниже) и даёт возможность на лету переключать модель, температуру, лимиты токенов, базовый URL и дополнительные параметры.
- Собственные профили можно хранить в отдельном файле и указывать путь через `LLM_DISPATCH_PROFILES`; относительные пути считаются от корня проекта (см. `src/navilake/workers/composition.py:83-103`).


Файл `config/llm/scenario_steps.json` позволяет задавать поведение каждого шага сценария оптимизации.

```json
{
  "initial": {
    "profile": "sql_optimizer",
    "message_role": "user",
    "prompt_template_path": "src/navilake/infrastructure/llm/templates/default_prompt_a.txt"
  },
  "followup": {
    "profile": "sql_checker",
    "message_role": "user",
    "prompt_template_path": "src/navilake/infrastructure/llm/templates/default_prompt_b.txt"
  }
}
```

- Для каждого шага можно задать отдельный профиль LLM, роль сообщения, собственный шаблон, сброс контекста (`reset_conversation`) и дополнительные переменные, доступные внутри шаблона (`extra_variables`).
- Настройки загружаются в `LLMProviderConfig` и применяются в `DefaultOptimizationScenario`, что позволяет комбинировать, например, дешёвую модель на первом шаге и более точную на завершающем (`src/navilake/infrastructure/llm/optimization_scenarios.py:55-123`).
- Как и профили, файл можно переопределять через `LLM_SCENARIO_STEP_PROFILES`; при отсутствии ключей используются значения по умолчанию из кода.

---

## Качество кода и тестирование

```bash
make fmt   # Форматирование кода (ruff + black)
make lint  # Статический анализ (ruff)
make type  # Проверка типов (mypy --strict)
make test  # Запуск тестов с покрытием (pytest)
poetry run import-linter contracts  # Проверка архитектурных контрактов
```
*   Pre-commit хуки гарантируют соблюдение стандартов перед каждым коммитом.

---

## Дорожная карта (Roadmap)

*   [ ] Интеграция со статистикой Trino для расчета экономического эффекта от оптимизаций.
*   [ ] Feedback loop: сбор метрик выполнения предложенных оптимизаций и авто-тюнинг промптов.
*   [ ] UI-дэшборд для визуализации рекомендаций и мониторинга задач.
*   [ ] Поддержка новых LLM-провайдеров через единый LLM-роутер.
*   [ ] A/B тестирование различных профилей LLM.

---

## Ограничения

*   REST API не включает аутентификацию, поэтому использование рекомендуется только в защищенных контурах.
*   Режим `stub` предназначен исключительно для тестирования и не выполняет реальный анализ.
*   Входной DDL должен однозначно определять каталог и схему (`<catalog>.<schema>`), иначе задача будет отклонена на этапе валидации.

---

## Команда и контакты

*   **Команда Boanerges**: @boanerges_team (Telegram)
*   **Вопросы и демо**: @avg_development (Telegram)
