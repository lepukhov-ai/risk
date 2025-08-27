# Feature Engineering для кредитного скоринга в R

Комплексная система создания и отбора признаков для моделей кредитного скоринга, включающая все основные методы feature engineering согласно современным практикам.

## 🎯 Основные возможности

- **Binning (Категоризация)**: Оптимальный биннинг с максимизацией Information Value (IV)
- **Композитные фичи**: Создание арифметических, статистических и логарифмических комбинаций
- **Tree-based интеракции**: Фичи на основе Random Forest и деревьев решений  
- **Полиномиальные фичи**: Создание степенных и интеракционных признаков
- **Gradient Boosting фичи**: Признаки на основе XGBoost и CatBoost
- **Отбор фичей**: Комплексные методы отбора по IV, корреляции, LASSO, Random Forest
- **Валидация стабильности**: Проверка стабильности через PSI (Population Stability Index)

## 📁 Структура проекта

```
risk/
├── feature_engineering.R          # Основной модуль создания фичей
├── feature_selection_utils.R      # Утилиты отбора и валидации фичей  
├── feature_engineering_example.R  # Полный пример использования
├── calculate_psi.R                 # Расчет PSI для мониторинга моделей
├── test_psi.R                     # Тесты функций PSI
└── README_feature_engineering.md  # Эта документация
```

## 🚀 Быстрый старт

### 1. Загрузка модулей

```r
# Загружаем основные модули
source("feature_engineering.R")
source("feature_selection_utils.R")

# Пример создания тестовых данных
set.seed(42)
n <- 1000

credit_data <- data.frame(
  age = round(rnorm(n, 35, 12)),
  income = exp(rnorm(n, 10, 0.8)),
  credit_score = round(rnorm(n, 650, 100)),
  debt_to_income = rbeta(n, 2, 5),
  loan_amount = exp(rnorm(n, 9, 0.6)),
  default = rbinom(n, 1, 0.2)  # целевая переменная
)
```

### 2. Создание всех типов фичей

```r
# Определяем переменные
numeric_vars <- c("age", "income", "credit_score", "debt_to_income", "loan_amount")
target_var <- "default"

# Создаем все фичи одним вызовом
result <- create_all_features(
  data = credit_data,
  target_name = target_var,
  numeric_vars = numeric_vars,
  create_binning = TRUE,
  create_composite = TRUE,
  create_tree_features = TRUE,
  create_polynomial = TRUE,
  create_boosting = TRUE,
  polynomial_degree = 2
)

enhanced_data <- result$train_data
```

### 3. Отбор лучших фичей

```r
# Комплексный отбор фичей
all_features <- names(enhanced_data)[names(enhanced_data) != target_var]
numeric_features <- all_features[sapply(enhanced_data[all_features], is.numeric)]

selection_result <- comprehensive_feature_selection(
  data = enhanced_data,
  target_name = target_var,
  feature_vars = numeric_features,
  iv_threshold = 0.02,
  correlation_threshold = 0.9
)

final_features <- selection_result$final_features
```

## 📊 Основные функции

### Создание фичей

#### `optimal_binning()`
Создает оптимальный биннинг для непрерывных переменных с максимизацией Information Value.

```r
# Биннинг для возраста
age_binning <- optimal_binning(
  data = credit_data,
  var_name = "age", 
  target_name = "default",
  n_bins = 5,
  method = "optimal"  # "equal_freq", "equal_width", "tree", "optimal"
)

print(age_binning$bin_stats)  # Статистики по бинам
print(age_binning$iv)         # Information Value
```

#### `create_composite_features()`
Создает композитные признаки через арифметические операции и агрегации.

```r
composite_data <- create_composite_features(
  data = credit_data,
  numeric_vars = numeric_vars,
  categorical_vars = NULL
)

# Создается: age_plus_income, age_minus_income, age_mult_income, 
#           numeric_mean, numeric_sd, age_log, age_sq, etc.
```

#### `create_tree_based_features()`
Создает фичи на основе деревьев решений и случайного леса.

```r
tree_data <- create_tree_based_features(
  data = credit_data,
  target_name = "default",
  feature_vars = numeric_vars,
  method = "random_forest"  # или "decision_tree"
)

# Создается: rf_pred_prob, rf_proximity_mean, rf_weighted_score
```

#### `create_polynomial_features()`
Создает полиномиальные и интеракционные признаки.

```r
poly_data <- create_polynomial_features(
  data = credit_data,
  numeric_vars = numeric_vars[1:4],  # ограничиваем для производительности
  degree = 2,
  interaction_only = FALSE
)

# Создается: age_pow2, age_x_income, age_pow2_x_income_pow1, etc.
```

#### `create_xgboost_features()`
Создает фичи на основе XGBoost модели.

```r
xgb_result <- create_xgboost_features(
  train_data = credit_data,
  test_data = NULL,
  target_name = "default",
  feature_vars = numeric_vars,
  create_leaf_features = TRUE
)

enhanced_data <- xgb_result$train_data
feature_importance <- xgb_result$feature_importance
```

### Отбор фичей

#### `select_features_by_iv()`
Отбирает фичи по информационной ценности.

```r
iv_result <- select_features_by_iv(
  data = enhanced_data,
  target_name = "default",
  iv_threshold = 0.02,
  max_features = 50
)

selected_features <- iv_result$selected_features
```

#### `remove_correlated_features()`
Удаляет высоко коррелированные фичи.

```r
cor_result <- remove_correlated_features(
  data = enhanced_data,
  feature_vars = selected_features,
  correlation_threshold = 0.9,
  target_name = "default",
  method = "iv_based"  # "random", "first", "iv_based"
)

remaining_features <- cor_result$remaining_features
```

#### `lasso_feature_selection()`
Отбор фичей через LASSO регрессию.

```r
lasso_result <- lasso_feature_selection(
  data = enhanced_data,
  target_name = "default",
  feature_vars = remaining_features,
  alpha = 1  # 1 = LASSO, 0 = Ridge
)

lasso_features <- lasso_result$selected_features
```

### Валидация

#### `validate_feature_stability()`
Проверяет стабильность фичей через PSI.

```r
# Разделяем данные на train/validation
train_idx <- sample(1:nrow(enhanced_data), 0.7 * nrow(enhanced_data))
train_data <- enhanced_data[train_idx, ]
valid_data <- enhanced_data[-train_idx, ]

stability_result <- validate_feature_stability(
  train_data = train_data,
  test_data = valid_data,
  feature_vars = final_features,
  psi_threshold = 0.2
)

stable_features <- stability_result$stable_features
```

#### `analyze_features()`
Комплексный анализ качества созданных фичей.

```r
analysis <- analyze_features(
  data = enhanced_data,
  target_name = "default",
  exclude_vars = c("id", "date")
)

print(analysis$iv_analysis)        # IV для всех фичей
print(analysis$high_correlations)  # Высоко коррелированные пары
```

## 📈 Методы биннинга

### 1. Equal Frequency
Разбивает данные на бины с одинаковым количеством наблюдений.

```r
binning <- optimal_binning(data, "income", "default", method = "equal_freq")
```

### 2. Equal Width  
Создает бины одинаковой ширины.

```r
binning <- optimal_binning(data, "income", "default", method = "equal_width")
```

### 3. Tree-based
Использует дерево решений для определения оптимальных точек разбиения.

```r
binning <- optimal_binning(data, "income", "default", method = "tree")
```

### 4. Optimal IV
Итеративная оптимизация для максимизации Information Value.

```r
binning <- optimal_binning(data, "income", "default", method = "optimal")
```

## 🔧 Интерпретация метрик

### Information Value (IV)
- **< 0.02**: Слабая предсказательная сила
- **0.02 - 0.1**: Средняя предсказательная сила  
- **0.1 - 0.3**: Сильная предсказательная сила
- **> 0.3**: Очень сильная предсказательная сила (возможно переобучение)

### Population Stability Index (PSI)
- **< 0.1**: Стабильная переменная
- **0.1 - 0.2**: Небольшие изменения  
- **> 0.2**: Значительные изменения (нестабильная)

### Weight of Evidence (WOE)
WOE = ln(% Bad / % Good)
- Положительный WOE: выше среднего риска
- Отрицательный WOE: ниже среднего риска

## 🎛️ Параметры настройки

### Биннинг
```r
optimal_binning(
  data = data,
  var_name = "variable",
  target_name = "target", 
  n_bins = "auto",        # или число
  method = "optimal"      # "equal_freq", "equal_width", "tree"
)
```

### Композитные фичи  
```r
create_composite_features(
  data = data,
  numeric_vars = vars,
  categorical_vars = cat_vars  # NULL если нет категориальных
)
```

### Полиномиальные фичи
```r
create_polynomial_features(
  data = data,
  numeric_vars = vars,
  degree = 2,             # степень полинома
  interaction_only = FALSE # только интеракции без степеней
)
```

### XGBoost фичи
```r
create_xgboost_features(
  train_data = train,
  test_data = test,
  target_name = target,
  feature_vars = vars,
  create_leaf_features = TRUE  # создавать ли фичи из листьев
)
```

## 📊 Визуализация

```r
# Загружаем дополнительные библиотеки для визуализации
library(ggplot2)
library(gridExtra)

# Визуализация результатов отбора
plot_feature_selection(selection_result)

# Корреляционная матрица
library(corrplot)
cor_matrix <- cor(enhanced_data[final_features], use = "complete.obs")
corrplot(cor_matrix, method = "color", order = "hclust")
```

## ⚠️ Рекомендации и лучшие практики

### 1. Обработка пропусков
```r
# Перед созданием фичей обработайте пропуски
data$income[is.na(data$income)] <- median(data$income, na.rm = TRUE)
```

### 2. Масштабирование
```r
# Для полиномиальных фичей всегда используйте масштабирование
scaled_data <- as.data.frame(scale(data[numeric_vars]))
```

### 3. Отбор фичей по этапам
```r
# Рекомендуемая последовательность:
# 1. IV отбор (порог 0.02+)
# 2. Удаление корреляций (порог 0.9)  
# 3. LASSO отбор
# 4. Проверка стабильности (PSI < 0.2)
# 5. Бизнес-валидация
```

### 4. Валидация
```r
# Всегда проверяйте на out-of-time выборке
# Используйте кросс-валидацию для оценки
# Мониторьте PSI в продакшене
```

### 5. Производительность
```r
# Ограничивайте количество фичей для полиномов
# Используйте max_features в отборе
# Регулярно удаляйте неинформативные фичи
```

## 🐛 Устранение проблем

### Ошибка: "Переменная не найдена"
```r
# Проверьте названия переменных
names(data)
# Убедитесь, что переменная существует и написана правильно
```

### Ошибка: "Недостаточно данных для биннинга" 
```r
# Увеличьте размер выборки или уменьшите количество бинов
binning <- optimal_binning(data, var, target, n_bins = 3)
```

### Предупреждение: "Высокая корреляция"
```r
# Это нормально - используйте remove_correlated_features()
clean_features <- remove_correlated_features(data, features, 0.9)
```

### Ошибка: "CatBoost не установлен"
```r
# Установите CatBoost или отключите его создание
result <- create_all_features(..., create_boosting = FALSE)
```

## 📚 Дополнительные ресурсы

- [Документация по XGBoost](https://xgboost.readthedocs.io/)
- [Руководство по CatBoost](https://catboost.ai/docs/)
- [Статья о биннинге в кредитном скоринге](https://www.listendata.com/2015/03/weight-of-evidence-woe-and-information.html)
- [PSI в модельном мониторинге](https://www.lexjansen.com/wuss/2017/47_Final_Paper_PDF.pdf)

## 🤝 Поддержка

При возникновении вопросов или проблем:

1. Проверьте этот README
2. Изучите примеры в `feature_engineering_example.R`
3. Проверьте совместимость версий пакетов
4. Убедитесь в корректности входных данных

## 📝 История изменений

- **v1.0**: Базовые функции биннинга и композитных фичей
- **v1.1**: Добавлены tree-based и полиномиальные фичи  
- **v1.2**: Интеграция XGBoost и CatBoost
- **v1.3**: Комплексные утилиты отбора фичей
- **v1.4**: Валидация стабильности и визуализация

---

**Автор**: AI Assistant  
**Версия**: 1.4  
**Дата**: 2025  
**Лицензия**: MIT