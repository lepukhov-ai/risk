# ==============================================================================
# Пример использования модуля Feature Engineering для кредитного скоринга
# ==============================================================================

# Загружаем модуль feature engineering
source("feature_engineering.R")

# Установка seed для воспроизводимости
set.seed(42)

# ==============================================================================
# 1. СОЗДАНИЕ ТЕСТОВОГО ДАТАСЕТА (имитация реальных данных кредитного скоринга)
# ==============================================================================

cat("Создание тестового датасета...\n")

# Размер датасета
n_samples <- 5000

# Создание синтетических данных, похожих на реальные данные кредитного скоринга
credit_data <- data.frame(
  # Демографические данные
  age = round(rnorm(n_samples, mean = 35, sd = 12)),
  income = exp(rnorm(n_samples, mean = 10, sd = 0.8)),  # логнормальное распределение
  employment_length = round(runif(n_samples, 0, 20)),
  
  # Кредитная история
  credit_score = round(rnorm(n_samples, mean = 650, sd = 100)),
  debt_to_income = rbeta(n_samples, 2, 5),  # отношение долга к доходу
  num_credit_accounts = rpois(n_samples, lambda = 3),
  num_delinquencies = rpois(n_samples, lambda = 0.5),
  
  # Заёмные характеристики
  loan_amount = exp(rnorm(n_samples, mean = 9, sd = 0.6)),
  loan_term = sample(c(12, 24, 36, 48, 60), n_samples, replace = TRUE, prob = c(0.1, 0.2, 0.4, 0.2, 0.1)),
  interest_rate = runif(n_samples, 0.05, 0.25),
  
  # Категориальные переменные
  education = sample(c("high_school", "college", "graduate", "postgraduate"), 
                    n_samples, replace = TRUE, prob = c(0.3, 0.4, 0.2, 0.1)),
  employment_type = sample(c("employed", "self_employed", "unemployed"), 
                          n_samples, replace = TRUE, prob = c(0.7, 0.2, 0.1)),
  home_ownership = sample(c("rent", "own", "mortgage"), 
                         n_samples, replace = TRUE, prob = c(0.4, 0.3, 0.3)),
  purpose = sample(c("debt_consolidation", "home_improvement", "major_purchase", "other"), 
                  n_samples, replace = TRUE, prob = c(0.4, 0.2, 0.2, 0.2))
)

# Ограничиваем возраст разумными пределами
credit_data$age <- pmax(18, pmin(80, credit_data$age))

# Ограничиваем кредитный рейтинг
credit_data$credit_score <- pmax(300, pmin(850, credit_data$credit_score))

# Создание целевой переменной (default) на основе логической зависимости
# Чем хуже кредитные характеристики, тем выше вероятность дефолта
default_probability <- plogis(
  -2.5 +  # базовая вероятность
  -0.02 * credit_data$age +  # молодые более рискованные
  -0.0001 * credit_data$income +  # больший доход снижает риск
  -0.005 * credit_data$credit_score +  # выше рейтинг - меньше риск
  2 * credit_data$debt_to_income +  # высокий DTI увеличивает риск
  0.1 * credit_data$num_delinquencies +  # просрочки увеличивают риск
  0.0001 * credit_data$loan_amount +  # большие суммы рискованнее
  0.01 * credit_data$interest_rate +  # высокая ставка связана с риском
  ifelse(credit_data$employment_type == "unemployed", 0.5, 0) +  # безработица увеличивает риск
  ifelse(credit_data$education == "high_school", 0.2, 0)  # образование влияет на риск
)

credit_data$default <- rbinom(n_samples, 1, default_probability)

# Добавляем некоторые пропуски для реалистичности
credit_data$income[sample(1:n_samples, 50)] <- NA
credit_data$employment_length[sample(1:n_samples, 100)] <- NA

cat("Тестовый датасет создан.\n")
cat("Размер:", nrow(credit_data), "наблюдений,", ncol(credit_data), "переменных\n")
cat("Доля дефолтов:", round(mean(credit_data$default), 3), "\n\n")

# ==============================================================================
# 2. РАЗДЕЛЕНИЕ НА ОБУЧАЮЩУЮ И ТЕСТОВУЮ ВЫБОРКИ
# ==============================================================================

# Создание индексов для разделения
train_idx <- sample(1:nrow(credit_data), size = floor(0.7 * nrow(credit_data)))
train_data <- credit_data[train_idx, ]
test_data <- credit_data[-train_idx, ]

cat("Данные разделены на:\n")
cat("- Обучающая выборка:", nrow(train_data), "наблюдений\n")
cat("- Тестовая выборка:", nrow(test_data), "наблюдений\n\n")

# ==============================================================================
# 3. ОПРЕДЕЛЕНИЕ ПЕРЕМЕННЫХ
# ==============================================================================

# Определяем типы переменных
numeric_vars <- c("age", "income", "employment_length", "credit_score", 
                 "debt_to_income", "num_credit_accounts", "num_delinquencies",
                 "loan_amount", "loan_term", "interest_rate")

categorical_vars <- c("education", "employment_type", "home_ownership", "purpose")

target_var <- "default"

cat("Переменные определены:\n")
cat("- Числовые переменные:", length(numeric_vars), "\n")
cat("- Категориальные переменные:", length(categorical_vars), "\n")
cat("- Целевая переменная:", target_var, "\n\n")

# ==============================================================================
# 4. ПРИМЕР 1: СОЗДАНИЕ ОТДЕЛЬНЫХ ТИПОВ ФИЧЕЙ
# ==============================================================================

cat("=== ПРИМЕР 1: СОЗДАНИЕ ОТДЕЛЬНЫХ ТИПОВ ФИЧЕЙ ===\n\n")

# 4.1 Биннинг
cat("4.1 Создание биннинг фичей...\n")
# Создаем биннинг для нескольких ключевых переменных
age_binning <- optimal_binning(train_data, "age", target_var, method = "optimal")
income_binning <- optimal_binning(train_data, "income", target_var, method = "optimal")
credit_score_binning <- optimal_binning(train_data, "credit_score", target_var, method = "optimal")

cat("Биннинг для возраста - IV:", round(age_binning$iv, 4), "\n")
cat("Биннинг для дохода - IV:", round(income_binning$iv, 4), "\n")
cat("Биннинг для кредитного рейтинга - IV:", round(credit_score_binning$iv, 4), "\n")

# Применяем биннинг
binning_rules <- list(age_binning, income_binning, credit_score_binning)
train_binned <- apply_binning(train_data, binning_rules)
test_binned <- apply_binning(test_data, binning_rules)

cat("Создано биннинг переменных. Новых фичей:", 
    ncol(train_binned) - ncol(train_data), "\n\n")

# 4.2 Композитные фичи
cat("4.2 Создание композитных фичей...\n")
train_composite <- create_composite_features(train_data, numeric_vars, categorical_vars)
test_composite <- create_composite_features(test_data, numeric_vars, categorical_vars)

cat("Создано композитных фичей:", 
    ncol(train_composite) - ncol(train_data), "\n\n")

# 4.3 Фичи на основе деревьев
cat("4.3 Создание фичей на основе деревьев...\n")
train_tree <- create_tree_based_features(train_data, target_var, numeric_vars[1:5], "random_forest")

cat("Создано древесных фичей:", 
    ncol(train_tree) - ncol(train_data), "\n\n")

# 4.4 Полиномиальные фичи
cat("4.4 Создание полиномиальных фичей...\n")
train_poly <- create_polynomial_features(train_data, numeric_vars[1:4], degree = 2)
test_poly <- create_polynomial_features(test_data, numeric_vars[1:4], degree = 2)

cat("Создано полиномиальных фичей:", 
    ncol(train_poly) - ncol(train_data), "\n\n")

# 4.5 XGBoost фичи
cat("4.5 Создание XGBoost фичей...\n")
xgb_result <- create_xgboost_features(train_data, test_data, target_var, numeric_vars[1:6])

cat("Создано XGBoost фичей:", 
    ncol(xgb_result$train_data) - ncol(train_data), "\n")
cat("Топ-5 важных переменных по XGBoost:\n")
print(head(xgb_result$feature_importance, 5))
cat("\n")

# ==============================================================================
# 5. ПРИМЕР 2: СОЗДАНИЕ ВСЕХ ФИЧЕЙ ОДНОВРЕМЕННО
# ==============================================================================

cat("=== ПРИМЕР 2: СОЗДАНИЕ ВСЕХ ФИЧЕЙ ОДНОВРЕМЕННО ===\n\n")

# Создаем все типы фичей за один вызов
all_features_result <- create_all_features(
  data = train_data,
  target_name = target_var,
  numeric_vars = numeric_vars,
  categorical_vars = categorical_vars,
  create_binning = TRUE,
  create_composite = TRUE,
  create_tree_features = TRUE,
  create_polynomial = TRUE,
  create_boosting = TRUE,
  polynomial_degree = 2,
  test_data = test_data
)

# Получаем результаты
train_all_features <- all_features_result$train_data
test_all_features <- all_features_result$test_data
feature_info <- all_features_result$feature_info

cat("Общее количество созданных фичей:", 
    ncol(train_all_features) - ncol(train_data), "\n\n")

# ==============================================================================
# 6. АНАЛИЗ КАЧЕСТВА СОЗДАННЫХ ФИЧЕЙ
# ==============================================================================

cat("=== АНАЛИЗ КАЧЕСТВА СОЗДАННЫХ ФИЧЕЙ ===\n\n")

# Анализируем созданные фичи
feature_analysis <- analyze_features(train_all_features, target_var)

cat("6.1 Топ-10 фичей по информационной ценности (IV):\n")
print(head(feature_analysis$iv_analysis, 10))
cat("\n")

cat("6.2 Высоко коррелированные пары фичей (|r| > 0.8):\n")
if (nrow(feature_analysis$high_correlations) > 0) {
  print(head(feature_analysis$high_correlations, 10))
} else {
  cat("Высоко коррелированных пар не найдено.\n")
}
cat("\n")

cat("6.3 Распределение фичей по предсказательной силе:\n")
power_summary <- table(feature_analysis$iv_analysis$predictive_power)
print(power_summary)
cat("\n")

# ==============================================================================
# 7. СРАВНЕНИЕ БАЗОВОЙ И РАСШИРЕННОЙ МОДЕЛИ
# ==============================================================================

cat("=== СРАВНЕНИЕ БАЗОВОЙ И РАСШИРЕННОЙ МОДЕЛИ ===\n\n")

# Подготовка данных для моделирования (убираем категориальные переменные для простоты)
# Базовая модель - только исходные числовые переменные
base_vars <- numeric_vars[complete.cases(train_data[numeric_vars])]
train_base <- train_data[base_vars]
train_base$target <- train_data[[target_var]]

# Расширенная модель - все созданные числовые фичи
enhanced_vars <- names(train_all_features)[sapply(train_all_features, is.numeric)]
enhanced_vars <- setdiff(enhanced_vars, target_var)
train_enhanced <- train_all_features[c(enhanced_vars, target_var)]

# Удаляем переменные с пропусками и бесконечными значениями
clean_enhanced_vars <- c()
for (var in enhanced_vars) {
  if (sum(is.finite(train_enhanced[[var]])) > 0.8 * nrow(train_enhanced)) {
    clean_enhanced_vars <- c(clean_enhanced_vars, var)
  }
}

train_enhanced_clean <- train_enhanced[c(clean_enhanced_vars, target_var)]
train_enhanced_clean <- train_enhanced_clean[complete.cases(train_enhanced_clean), ]

cat("Базовая модель: ", length(base_vars), " переменных\n")
cat("Расширенная модель: ", length(clean_enhanced_vars), " переменных\n")
cat("Отношение: ", round(length(clean_enhanced_vars) / length(base_vars), 1), "x\n\n")

# Простое сравнение через логистическую регрессию
if (nrow(train_enhanced_clean) > 100 && length(clean_enhanced_vars) > 0) {
  
  # Базовая модель
  base_formula <- paste("target ~", paste(base_vars, collapse = " + "))
  base_model <- glm(as.formula(base_formula), data = train_base, family = binomial())
  
  # Расширенная модель (используем только топ фичи чтобы избежать переобучения)
  top_features <- head(feature_analysis$iv_analysis$variable, min(15, length(clean_enhanced_vars)))
  enhanced_formula <- paste("target ~", paste(top_features, collapse = " + "))
  enhanced_model <- glm(as.formula(enhanced_formula), data = train_enhanced_clean, family = binomial())
  
  cat("AIC базовой модели: ", round(AIC(base_model), 2), "\n")
  cat("AIC расширенной модели: ", round(AIC(enhanced_model), 2), "\n")
  
  if (AIC(enhanced_model) < AIC(base_model)) {
    cat("✓ Расширенная модель показывает лучшее качество!\n")
  } else {
    cat("⚠ Базовая модель показывает лучшее качество.\n")
  }
}

# ==============================================================================
# 8. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ==============================================================================

cat("\n=== СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ===\n")

# Сохраняем обработанные данные
write.csv(train_all_features, "train_with_features.csv", row.names = FALSE)
write.csv(test_all_features, "test_with_features.csv", row.names = FALSE)

# Сохраняем анализ фичей
write.csv(feature_analysis$iv_analysis, "feature_analysis.csv", row.names = FALSE)

cat("Результаты сохранены:\n")
cat("- train_with_features.csv: обучающие данные с фичами\n")
cat("- test_with_features.csv: тестовые данные с фичами\n") 
cat("- feature_analysis.csv: анализ качества фичей\n")

# ==============================================================================
# 9. РЕКОМЕНДАЦИИ ПО ИСПОЛЬЗОВАНИЮ
# ==============================================================================

cat("\n=== РЕКОМЕНДАЦИИ ПО ИСПОЛЬЗОВАНИЮ ===\n\n")

cat("1. ОТБОР ФИЧЕЙ:\n")
cat("   - Используйте фичи с IV > 0.1 для основной модели\n")
cat("   - Удалите высоко коррелированные фичи (|r| > 0.8)\n")
cat("   - Проверьте фичи на стабильность во времени\n\n")

cat("2. ВАЛИДАЦИЯ:\n")
cat("   - Используйте кросс-валидацию для оценки качества\n")
cat("   - Проверьте фичи на переобучение\n")
cat("   - Тестируйте на out-of-time выборке\n\n")

cat("3. ПРОИЗВОДСТВЕННОЕ ИСПОЛЬЗОВАНИЕ:\n")
cat("   - Мониторьте стабильность фичей через PSI\n")
cat("   - Документируйте бизнес-логику созданных фичей\n")
cat("   - Регулярно пересчитывайте биннинг правила\n\n")

cat("4. ОПТИМИЗАЦИЯ:\n")
cat("   - Экспериментируйте с разными методами биннинга\n")
cat("   - Подбирайте оптимальную степень полиномов\n")
cat("   - Настраивайте параметры моделей бустинга\n\n")

cat("Пример завершен успешно! 🎉\n")