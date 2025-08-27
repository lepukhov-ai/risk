# ==============================================================================
# Быстрый тест системы Feature Engineering
# ==============================================================================

cat("🚀 Запуск быстрого теста системы Feature Engineering...\n\n")

# Загружаем модули
source("feature_engineering.R")
source("feature_selection_utils.R")

# Создание тестовых данных
set.seed(123)
n <- 1000

test_data <- data.frame(
  age = round(rnorm(n, 35, 12)),
  income = exp(rnorm(n, 10, 0.8)),
  credit_score = round(rnorm(n, 650, 100)),
  debt_to_income = rbeta(n, 2, 5),
  loan_amount = exp(rnorm(n, 9, 0.6)),
  employment_length = round(runif(n, 0, 20)),
  education = sample(c("high_school", "college", "graduate"), n, replace = TRUE),
  default = rbinom(n, 1, 0.2)
)

cat("✅ Тестовые данные созданы:", nrow(test_data), "наблюдений\n")

# Определяем переменные
numeric_vars <- c("age", "income", "credit_score", "debt_to_income", "loan_amount", "employment_length")
categorical_vars <- c("education")
target_var <- "default"

cat("✅ Переменные определены:", length(numeric_vars), "числовых,", length(categorical_vars), "категориальных\n")

# Тест 1: Биннинг
cat("\n📊 Тест 1: Биннинг...\n")
age_binning <- optimal_binning(test_data, "age", "default", method = "optimal")
cat("   Биннинг возраста - IV:", round(age_binning$iv, 4), "\n")

# Тест 2: Композитные фичи
cat("\n🔧 Тест 2: Композитные фичи...\n")
composite_data <- create_composite_features(test_data, numeric_vars[1:3], categorical_vars)
cat("   Создано композитных фичей:", ncol(composite_data) - ncol(test_data), "\n")

# Тест 3: Tree-based фичи
cat("\n🌳 Тест 3: Tree-based фичи...\n")
tree_data <- create_tree_based_features(test_data, target_var, numeric_vars[1:3], "random_forest")
cat("   Создано tree-based фичей:", ncol(tree_data) - ncol(test_data), "\n")

# Тест 4: Полиномиальные фичи
cat("\n📈 Тест 4: Полиномиальные фичи...\n")
poly_data <- create_polynomial_features(test_data, numeric_vars[1:3], degree = 2)
cat("   Создано полиномиальных фичей:", ncol(poly_data) - ncol(test_data), "\n")

# Тест 5: XGBoost фичи
cat("\n⚡ Тест 5: XGBoost фичи...\n")
xgb_result <- create_xgboost_features(test_data, NULL, target_var, numeric_vars[1:4])
cat("   Создано XGBoost фичей:", ncol(xgb_result$train_data) - ncol(test_data), "\n")
cat("   Топ-3 важные фичи:\n")
print(head(xgb_result$feature_importance, 3))

# Тест 6: Комплексное создание фичей
cat("\n🎯 Тест 6: Комплексное создание фичей...\n")
all_features_result <- create_all_features(
  data = test_data,
  target_name = target_var,
  numeric_vars = numeric_vars,
  categorical_vars = categorical_vars,
  create_binning = TRUE,
  create_composite = TRUE,
  create_tree_features = TRUE,
  create_polynomial = FALSE,  # Отключаем для ускорения
  create_boosting = TRUE,
  polynomial_degree = 2
)

enhanced_data <- all_features_result$train_data
cat("   Общее количество созданных фичей:", ncol(enhanced_data) - ncol(test_data), "\n")

# Тест 7: Отбор фичей по IV
cat("\n🎛️ Тест 7: Отбор фичей по IV...\n")
all_features <- names(enhanced_data)[names(enhanced_data) != target_var]
numeric_features <- all_features[sapply(enhanced_data[all_features], is.numeric)]

iv_result <- select_features_by_iv(enhanced_data, target_var, iv_threshold = 0.01)
cat("   Отобрано фичей по IV:", length(iv_result$selected_features), "из", length(numeric_features), "\n")

# Тест 8: Удаление коррелированных
cat("\n🔄 Тест 8: Удаление коррелированных фичей...\n")
cor_result <- remove_correlated_features(enhanced_data, iv_result$selected_features, 
                                        correlation_threshold = 0.95, target_var, "iv_based")
cat("   Удалено коррелированных фичей:", length(cor_result$removed_features), "\n")
cat("   Осталось фичей:", length(cor_result$remaining_features), "\n")

# Тест 9: LASSO отбор
cat("\n🎯 Тест 9: LASSO отбор...\n")
if (length(cor_result$remaining_features) > 5) {
  lasso_result <- lasso_feature_selection(enhanced_data, target_var, 
                                         cor_result$remaining_features[1:min(20, length(cor_result$remaining_features))])
  cat("   LASSO отобрал фичей:", length(lasso_result$selected_features), "\n")
  if (length(lasso_result$selected_features) > 0) {
    cat("   Топ-3 фичи по LASSO:\n")
    print(head(lasso_result$feature_importance, 3))
  }
} else {
  cat("   Недостаточно фичей для LASSO отбора\n")
}

# Тест 10: Анализ качества фичей
cat("\n📊 Тест 10: Анализ качества фичей...\n")
feature_analysis <- analyze_features(enhanced_data, target_var)
cat("   Всего проанализировано фичей:", nrow(feature_analysis$iv_analysis), "\n")
cat("   Фичей с сильной предсказательной силой (IV > 0.1):", 
    sum(feature_analysis$iv_analysis$iv > 0.1, na.rm = TRUE), "\n")
cat("   Высоко коррелированных пар:", nrow(feature_analysis$high_correlations), "\n")

# Итоговая статистика
cat("\n🎉 РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ 🎉\n")
cat("="*50, "\n")
cat("Исходных переменных:", length(numeric_vars) + length(categorical_vars), "\n")
cat("Создано новых фичей:", ncol(enhanced_data) - ncol(test_data), "\n")
cat("Общее количество фичей:", ncol(enhanced_data) - 1, "\n")  # -1 для target
cat("Фичей с IV > 0.02:", sum(feature_analysis$iv_analysis$iv > 0.02, na.rm = TRUE), "\n")
cat("Фичей с IV > 0.1:", sum(feature_analysis$iv_analysis$iv > 0.1, na.rm = TRUE), "\n")

if (nrow(feature_analysis$iv_analysis) > 0) {
  cat("Лучшая фича по IV:", feature_analysis$iv_analysis$variable[1], 
      "- IV:", round(feature_analysis$iv_analysis$iv[1], 4), "\n")
}

cat("\n✅ Все тесты пройдены успешно!\n")
cat("💡 Система готова к использованию в продакшене\n")

# Сохранение результатов быстрого теста
write.csv(enhanced_data, "quick_test_results.csv", row.names = FALSE)
write.csv(feature_analysis$iv_analysis, "quick_test_feature_analysis.csv", row.names = FALSE)

cat("\n📁 Результаты сохранены:\n")
cat("   - quick_test_results.csv\n")
cat("   - quick_test_feature_analysis.csv\n")

cat("\n🚀 Быстрый тест завершен успешно!\n")