# ==============================================================================
# ГЛАВНЫЙ ФАЙЛ СИСТЕМЫ FEATURE ENGINEERING ДЛЯ КРЕДИТНОГО СКОРИНГА
# ==============================================================================
# 
# Этот файл объединяет все модули системы создания и отбора фичей
# Загрузите только этот файл для полного доступа ко всем функциям
#
# Автор: AI Assistant
# Версия: 1.0
# Дата: 2025
#
# ==============================================================================

cat("🚀 Загрузка системы Feature Engineering для кредитного скоринга...\n")

# Проверка и установка необходимых пакетов
required_packages <- c(
  "dplyr", "randomForest", "rpart", "xgboost", "corrplot", 
  "VIM", "car", "gridExtra", "ggplot2", "MASS", "glmnet", 
  "pROC", "reshape2"
)

# Установка отсутствующих пакетов
missing_packages <- required_packages[!required_packages %in% installed.packages()[,"Package"]]
if(length(missing_packages) > 0) {
  cat("📦 Установка отсутствующих пакетов:", paste(missing_packages, collapse = ", "), "\n")
  install.packages(missing_packages, dependencies = TRUE, quiet = TRUE)
}

# Загрузка пакетов
suppressPackageStartupMessages({
  library(dplyr)
  library(randomForest)
  library(rpart) 
  library(xgboost)
  library(corrplot)
  library(VIM)
  library(car)
  library(gridExtra)
  library(ggplot2)
  library(MASS)
  library(glmnet)
  library(pROC)
  library(reshape2)
})

# Загрузка модулей системы
tryCatch({
  source("feature_engineering.R")
  cat("✅ Модуль feature_engineering.R загружен\n")
}, error = function(e) {
  cat("❌ Ошибка загрузки feature_engineering.R:", e$message, "\n")
})

tryCatch({
  source("feature_selection_utils.R")
  cat("✅ Модуль feature_selection_utils.R загружен\n")
}, error = function(e) {
  cat("❌ Ошибка загрузки feature_selection_utils.R:", e$message, "\n")
})

# ==============================================================================
# ГЛАВНАЯ ФУНКЦИЯ ДЛЯ ПОЛНОГО ЦИКЛА FEATURE ENGINEERING
# ==============================================================================

#' Полный цикл feature engineering: создание + отбор + валидация
#' @param data датафрейм с исходными данными
#' @param target_name название целевой переменной
#' @param numeric_vars список числовых переменных
#' @param categorical_vars список категориальных переменных
#' @param test_data тестовые данные (опционально)
#' @param config список настроек (опционально)
#' @return список с результатами полного цикла
full_feature_engineering_pipeline <- function(data, target_name, numeric_vars, 
                                             categorical_vars = NULL, test_data = NULL,
                                             config = list()) {
  
  # Настройки по умолчанию
  default_config <- list(
    # Создание фичей
    create_binning = TRUE,
    create_composite = TRUE,
    create_tree_features = TRUE,
    create_polynomial = TRUE,
    create_boosting = TRUE,
    polynomial_degree = 2,
    
    # Отбор фичей
    iv_threshold = 0.02,
    correlation_threshold = 0.9,
    lasso_alpha = 1,
    rf_importance_threshold = 0.001,
    
    # Валидация
    psi_threshold = 0.2,
    max_final_features = 50,
    
    # Производительность
    max_polynomial_vars = 6,
    max_boosting_vars = 10
  )
  
  # Объединение с пользовательскими настройками
  config <- modifyList(default_config, config)
  
  cat("🎯 ПОЛНЫЙ ЦИКЛ FEATURE ENGINEERING\n")
  cat("="*50, "\n")
  cat("Исходные данные:", nrow(data), "наблюдений,", ncol(data), "переменных\n")
  cat("Числовых переменных:", length(numeric_vars), "\n")
  cat("Категориальных переменных:", length(categorical_vars), "\n\n")
  
  # Этап 1: Создание фичей
  cat("🔧 ЭТАП 1: СОЗДАНИЕ ФИЧЕЙ\n")
  cat("-"*30, "\n")
  
  # Ограничиваем переменные для производительности
  poly_vars <- numeric_vars[1:min(config$max_polynomial_vars, length(numeric_vars))]
  boost_vars <- numeric_vars[1:min(config$max_boosting_vars, length(numeric_vars))]
  
  feature_result <- create_all_features(
    data = data,
    target_name = target_name,
    numeric_vars = if(config$create_polynomial) poly_vars else numeric_vars,
    categorical_vars = categorical_vars,
    create_binning = config$create_binning,
    create_composite = config$create_composite,
    create_tree_features = config$create_tree_features,
    create_polynomial = config$create_polynomial,
    create_boosting = config$create_boosting,
    polynomial_degree = config$polynomial_degree,
    test_data = test_data
  )
  
  enhanced_data <- feature_result$train_data
  enhanced_test <- feature_result$test_data
  
  cat("Создано новых фичей:", ncol(enhanced_data) - ncol(data), "\n\n")
  
  # Этап 2: Первичный анализ фичей
  cat("📊 ЭТАП 2: АНАЛИЗ СОЗДАННЫХ ФИЧЕЙ\n")
  cat("-"*35, "\n")
  
  analysis_result <- analyze_features(enhanced_data, target_name)
  
  cat("Всего числовых фичей для анализа:", nrow(analysis_result$iv_analysis), "\n")
  cat("Фичей с IV > 0.02:", sum(analysis_result$iv_analysis$iv > 0.02, na.rm = TRUE), "\n")
  cat("Фичей с IV > 0.1:", sum(analysis_result$iv_analysis$iv > 0.1, na.rm = TRUE), "\n")
  cat("Высоко коррелированных пар:", nrow(analysis_result$high_correlations), "\n\n")
  
  # Этап 3: Комплексный отбор фичей
  cat("🎯 ЭТАП 3: ОТБОР ФИЧЕЙ\n")
  cat("-"*25, "\n")
  
  # Получаем все числовые фичи (исключая целевую)
  all_features <- names(enhanced_data)[names(enhanced_data) != target_name]
  numeric_features <- all_features[sapply(enhanced_data[all_features], is.numeric)]
  
  selection_result <- comprehensive_feature_selection(
    data = enhanced_data,
    target_name = target_name,
    feature_vars = numeric_features,
    iv_threshold = config$iv_threshold,
    correlation_threshold = config$correlation_threshold,
    lasso_alpha = config$lasso_alpha,
    rf_importance_threshold = config$rf_importance_threshold
  )
  
  # Ограничиваем количество финальных фичей
  final_features <- head(selection_result$final_features, config$max_final_features)
  
  cat("Финальное количество отобранных фичей:", length(final_features), "\n\n")
  
  # Этап 4: Валидация стабильности (если есть тестовые данные)
  stability_result <- NULL
  if (!is.null(enhanced_test)) {
    cat("🔍 ЭТАП 4: ВАЛИДАЦИЯ СТАБИЛЬНОСТИ\n")
    cat("-"*35, "\n")
    
    stability_result <- validate_feature_stability(
      train_data = enhanced_data,
      test_data = enhanced_test,
      feature_vars = final_features,
      psi_threshold = config$psi_threshold
    )
    
    stable_features <- stability_result$stable_features
    cat("Стабильных фичей (PSI <", config$psi_threshold, "):", length(stable_features), "\n")
    cat("Нестабильных фичей:", stability_result$unstable_count, "\n\n")
    
    # Обновляем финальный список только стабильными фичами
    final_features <- stable_features
  }
  
  # Этап 5: Подготовка финальных данных
  cat("📋 ЭТАП 5: ПОДГОТОВКА ФИНАЛЬНЫХ ДАННЫХ\n")
  cat("-"*40, "\n")
  
  # Финальные датасеты
  final_train_data <- enhanced_data[c(final_features, target_name)]
  final_test_data <- if (!is.null(enhanced_test)) enhanced_test[c(final_features, target_name)] else NULL
  
  # Удаляем строки с пропусками в финальных фичах
  final_train_data <- final_train_data[complete.cases(final_train_data), ]
  if (!is.null(final_test_data)) {
    final_test_data <- final_test_data[complete.cases(final_test_data), ]
  }
  
  cat("Финальный обучающий датасет:", nrow(final_train_data), "наблюдений,", 
      length(final_features), "фичей\n")
  if (!is.null(final_test_data)) {
    cat("Финальный тестовый датасет:", nrow(final_test_data), "наблюдений\n")
  }
  
  # Создание отчета
  report <- list(
    summary = data.frame(
      metric = c("Исходные переменные", "Создано новых фичей", "Всего фичей после создания",
                "Фичей после IV отбора", "Фичей после удаления корреляций", 
                "Фичей после LASSO", "Фичей после RF", "Финальных фичей"),
      value = c(length(numeric_vars) + length(categorical_vars),
               ncol(enhanced_data) - ncol(data),
               ncol(enhanced_data) - 1,
               length(selection_result$iv_result$selected_features),
               length(selection_result$correlation_result$remaining_features),
               length(selection_result$lasso_result$selected_features),
               length(selection_result$rf_result$selected_features),
               length(final_features))
    ),
    config_used = config
  )
  
  cat("\n🎉 ПОЛНЫЙ ЦИКЛ ЗАВЕРШЕН УСПЕШНО!\n")
  cat("="*50, "\n\n")
  
  # Возвращаем полные результаты
  return(list(
    # Финальные данные
    final_train_data = final_train_data,
    final_test_data = final_test_data,
    final_features = final_features,
    
    # Промежуточные результаты
    enhanced_train_data = enhanced_data,
    enhanced_test_data = enhanced_test,
    feature_creation_result = feature_result,
    feature_analysis = analysis_result,
    feature_selection = selection_result,
    stability_validation = stability_result,
    
    # Отчеты
    report = report,
    config = config
  ))
}

# ==============================================================================
# УТИЛИТЫ ДЛЯ БЫСТРОГО СТАРТА
# ==============================================================================

#' Быстрое создание тестового датасета для демонстрации
#' @param n количество наблюдений
#' @param default_rate доля дефолтов
#' @return датафрейм с синтетическими данными кредитного скоринга
create_sample_credit_data <- function(n = 1000, default_rate = 0.2) {
  set.seed(42)
  
  data <- data.frame(
    # Демографические данные
    age = round(rnorm(n, 35, 12)),
    income = exp(rnorm(n, 10, 0.8)),
    employment_length = round(runif(n, 0, 20)),
    
    # Кредитная история
    credit_score = round(rnorm(n, 650, 100)),
    debt_to_income = rbeta(n, 2, 5),
    num_credit_accounts = rpois(n, lambda = 3),
    num_delinquencies = rpois(n, lambda = 0.5),
    
    # Характеристики займа
    loan_amount = exp(rnorm(n, 9, 0.6)),
    loan_term = sample(c(12, 24, 36, 48, 60), n, replace = TRUE),
    interest_rate = runif(n, 0.05, 0.25),
    
    # Категориальные переменные
    education = sample(c("high_school", "college", "graduate"), n, replace = TRUE),
    employment_type = sample(c("employed", "self_employed", "unemployed"), n, replace = TRUE),
    home_ownership = sample(c("rent", "own", "mortgage"), n, replace = TRUE)
  )
  
  # Ограничиваем значения
  data$age <- pmax(18, pmin(80, data$age))
  data$credit_score <- pmax(300, pmin(850, data$credit_score))
  
  # Создаем логичную целевую переменную
  default_prob <- plogis(
    -2.5 + 
    -0.02 * data$age +
    -0.0001 * data$income +
    -0.005 * data$credit_score +
    2 * data$debt_to_income +
    0.1 * data$num_delinquencies +
    ifelse(data$employment_type == "unemployed", 0.5, 0)
  )
  
  data$default <- rbinom(n, 1, default_prob)
  
  return(data)
}

#' Быстрый пример использования всей системы
quick_demo <- function() {
  cat("🎯 БЫСТРАЯ ДЕМОНСТРАЦИЯ СИСТЕМЫ FEATURE ENGINEERING\n")
  cat("="*55, "\n\n")
  
  # Создаем тестовые данные
  cat("📊 Создание тестовых данных...\n")
  data <- create_sample_credit_data(n = 800)
  
  # Разделяем на train/test
  train_idx <- sample(1:nrow(data), 0.7 * nrow(data))
  train_data <- data[train_idx, ]
  test_data <- data[-train_idx, ]
  
  cat("   Обучающая выборка:", nrow(train_data), "наблюдений\n")
  cat("   Тестовая выборка:", nrow(test_data), "наблюдений\n\n")
  
  # Определяем переменные
  numeric_vars <- c("age", "income", "employment_length", "credit_score", 
                   "debt_to_income", "num_credit_accounts", "num_delinquencies",
                   "loan_amount", "loan_term", "interest_rate")
  categorical_vars <- c("education", "employment_type", "home_ownership")
  target_var <- "default"
  
  # Запускаем полный цикл
  result <- full_feature_engineering_pipeline(
    data = train_data,
    target_name = target_var,
    numeric_vars = numeric_vars,
    categorical_vars = categorical_vars,
    test_data = test_data,
    config = list(
      max_polynomial_vars = 4,  # Ограничиваем для демо
      max_final_features = 20
    )
  )
  
  # Выводим результаты
  cat("📋 ИТОГОВЫЕ РЕЗУЛЬТАТЫ:\n")
  print(result$report$summary)
  
  cat("\n🏆 ТОП-10 ФИНАЛЬНЫХ ФИЧЕЙ:\n")
  if (length(result$final_features) > 0) {
    top_features <- head(result$final_features, 10)
    for (i in seq_along(top_features)) {
      cat(sprintf("%2d. %s\n", i, top_features[i]))
    }
  }
  
  cat("\n✅ Демонстрация завершена успешно!\n")
  cat("💾 Результаты доступны в переменной result\n\n")
  
  return(result)
}

# ==============================================================================
# ФИНАЛИЗАЦИЯ ЗАГРУЗКИ
# ==============================================================================

cat("\n🎉 СИСТЕМА FEATURE ENGINEERING ЗАГРУЖЕНА УСПЕШНО!\n")
cat("="*50, "\n")
cat("📚 Доступные функции:\n")
cat("   🔧 Создание фичей:\n")
cat("      - create_all_features()\n")
cat("      - optimal_binning()\n") 
cat("      - create_composite_features()\n")
cat("      - create_polynomial_features()\n")
cat("      - create_xgboost_features()\n")
cat("   \n")
cat("   🎯 Отбор фичей:\n")
cat("      - comprehensive_feature_selection()\n")
cat("      - select_features_by_iv()\n")
cat("      - remove_correlated_features()\n")
cat("      - lasso_feature_selection()\n")
cat("   \n")
cat("   🔍 Валидация:\n")
cat("      - validate_feature_stability()\n")
cat("      - analyze_features()\n")
cat("   \n")
cat("   🚀 Главные функции:\n")
cat("      - full_feature_engineering_pipeline()\n")
cat("      - quick_demo()\n")
cat("      - create_sample_credit_data()\n")
cat("\n")
cat("💡 Для быстрого старта выполните: quick_demo()\n")
cat("📖 Для полной документации см: README_feature_engineering.md\n")
cat("🧪 Для тестирования выполните: source('quick_test.R')\n")
cat("\n")