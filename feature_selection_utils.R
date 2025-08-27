# ==============================================================================
# Утилиты для отбора и валидации фичей в кредитном скоринге
# ==============================================================================

# Необходимые библиотеки
if (!require(pacman)) install.packages("pacman")
pacman::p_load(
  dplyr,
  corrplot,
  VIM,
  MASS,
  glmnet,
  randomForest,
  pROC,
  ggplot2,
  gridExtra
)

# ==============================================================================
# 1. ОТБОР ФИЧЕЙ ПО ИНФОРМАЦИОННОЙ ЦЕННОСТИ
# ==============================================================================

#' Отбор фичей по информационной ценности (IV)
#' @param data датафрейм с фичами
#' @param target_name название целевой переменной
#' @param iv_threshold минимальный порог IV (по умолчанию 0.02)
#' @param max_features максимальное количество фичей (по умолчанию NULL)
select_features_by_iv <- function(data, target_name, iv_threshold = 0.02, max_features = NULL) {
  
  # Получаем список числовых переменных (исключая целевую)
  numeric_vars <- names(data)[sapply(data, is.numeric) & names(data) != target_name]
  
  # Рассчитываем IV для каждой переменной
  iv_results <- data.frame(
    variable = character(),
    iv = numeric(),
    stringsAsFactors = FALSE
  )
  
  for (var in numeric_vars) {
    if (sum(!is.na(data[[var]])) > 10) {
      # Используем функцию из feature_engineering.R
      binning_result <- optimal_binning(data, var, target_name, n_bins = 5, method = "equal_freq")
      iv_value <- binning_result$iv
      
      iv_results <- rbind(iv_results, data.frame(
        variable = var,
        iv = iv_value,
        stringsAsFactors = FALSE
      ))
    }
  }
  
  # Фильтрация по порогу IV
  selected_features <- iv_results[iv_results$iv >= iv_threshold, ]
  selected_features <- selected_features[order(selected_features$iv, decreasing = TRUE), ]
  
  # Ограничение по максимальному количеству
  if (!is.null(max_features) && nrow(selected_features) > max_features) {
    selected_features <- selected_features[1:max_features, ]
  }
  
  return(list(
    selected_features = selected_features$variable,
    iv_scores = selected_features,
    total_features_analyzed = length(numeric_vars),
    features_selected = nrow(selected_features)
  ))
}

# ==============================================================================
# 2. УДАЛЕНИЕ КОРРЕЛИРОВАННЫХ ФИЧЕЙ
# ==============================================================================

#' Удаление высоко коррелированных фичей
#' @param data датафрейм с фичами
#' @param feature_vars список переменных для анализа
#' @param correlation_threshold порог корреляции (по умолчанию 0.9)
#' @param method метод выбора: "random", "first", "iv_based"
remove_correlated_features <- function(data, feature_vars, correlation_threshold = 0.9, 
                                     target_name = NULL, method = "iv_based") {
  
  # Рассчитываем корреляционную матрицу
  cor_matrix <- cor(data[feature_vars], use = "complete.obs")
  
  # Находим высоко коррелированные пары
  high_cor_pairs <- c()
  to_remove <- c()
  
  for (i in 1:(length(feature_vars) - 1)) {
    for (j in (i + 1):length(feature_vars)) {
      if (abs(cor_matrix[i, j]) >= correlation_threshold && !is.na(cor_matrix[i, j])) {
        var1 <- feature_vars[i]
        var2 <- feature_vars[j]
        
        high_cor_pairs <- c(high_cor_pairs, paste(var1, "vs", var2, 
                                                 "(r =", round(cor_matrix[i, j], 3), ")"))
        
        # Выбираем переменную для удаления
        if (method == "random") {
          to_remove <- c(to_remove, sample(c(var1, var2), 1))
        } else if (method == "first") {
          to_remove <- c(to_remove, var2)
        } else if (method == "iv_based" && !is.null(target_name)) {
          # Выбираем переменную с меньшим IV
          iv1 <- optimal_binning(data, var1, target_name, n_bins = 5)$iv
          iv2 <- optimal_binning(data, var2, target_name, n_bins = 5)$iv
          to_remove <- c(to_remove, ifelse(iv1 >= iv2, var2, var1))
        } else {
          to_remove <- c(to_remove, var2)  # по умолчанию удаляем вторую
        }
      }
    }
  }
  
  # Удаляем дубликаты
  to_remove <- unique(to_remove)
  remaining_features <- setdiff(feature_vars, to_remove)
  
  return(list(
    remaining_features = remaining_features,
    removed_features = to_remove,
    high_correlations = high_cor_pairs,
    correlation_matrix = cor_matrix,
    features_removed_count = length(to_remove)
  ))
}

# ==============================================================================
# 3. ОТБОР ФИЧЕЙ С ПОМОЩЬЮ REGULARIZATION
# ==============================================================================

#' Отбор фичей с помощью LASSO регрессии
#' @param data датафрейм с фичами
#' @param target_name название целевой переменной
#' @param feature_vars список переменных для отбора
#' @param alpha параметр регуляризации (1 = LASSO, 0 = Ridge)
lasso_feature_selection <- function(data, target_name, feature_vars, alpha = 1) {
  
  # Подготовка данных
  complete_idx <- complete.cases(data[c(target_name, feature_vars)])
  clean_data <- data[complete_idx, ]
  
  # Матрица признаков и целевая переменная
  X <- as.matrix(clean_data[feature_vars])
  y <- clean_data[[target_name]]
  
  # Кросс-валидация для выбора лямбды
  cv_lasso <- cv.glmnet(X, y, family = "binomial", alpha = alpha, nfolds = 5)
  
  # Обучение модели с оптимальной лямбдой
  lasso_model <- glmnet(X, y, family = "binomial", alpha = alpha, lambda = cv_lasso$lambda.min)
  
  # Получение коэффициентов
  coefficients <- coef(lasso_model, s = cv_lasso$lambda.min)
  selected_features <- rownames(coefficients)[coefficients[, 1] != 0]
  selected_features <- selected_features[selected_features != "(Intercept)"]
  
  # Важность фичей (абсолютные значения коэффициентов)
  feature_importance <- data.frame(
    feature = selected_features,
    coefficient = coefficients[selected_features, 1],
    abs_coefficient = abs(coefficients[selected_features, 1]),
    stringsAsFactors = FALSE
  )
  feature_importance <- feature_importance[order(feature_importance$abs_coefficient, decreasing = TRUE), ]
  
  return(list(
    selected_features = selected_features,
    feature_importance = feature_importance,
    model = lasso_model,
    cv_results = cv_lasso,
    lambda_min = cv_lasso$lambda.min,
    lambda_1se = cv_lasso$lambda.1se
  ))
}

# ==============================================================================
# 4. ОТБОР ФИЧЕЙ С ПОМОЩЬЮ СЛУЧАЙНОГО ЛЕСА
# ==============================================================================

#' Отбор фичей с помощью важности Random Forest
#' @param data датафрейм с фичами
#' @param target_name название целевой переменной
#' @param feature_vars список переменных для отбора
#' @param importance_threshold минимальный порог важности
rf_feature_selection <- function(data, target_name, feature_vars, importance_threshold = 0.001) {
  
  # Подготовка данных
  complete_idx <- complete.cases(data[c(target_name, feature_vars)])
  clean_data <- data[complete_idx, ]
  
  # Формула для модели
  formula_str <- paste(target_name, "~", paste(feature_vars, collapse = " + "))
  
  # Обучение Random Forest
  rf_model <- randomForest(as.formula(formula_str), data = clean_data, 
                          importance = TRUE, ntree = 100)
  
  # Получение важности фичей
  importance_scores <- importance(rf_model)
  
  # Создание датафрейма с важностью
  feature_importance <- data.frame(
    feature = rownames(importance_scores),
    mean_decrease_accuracy = importance_scores[, "MeanDecreaseAccuracy"],
    mean_decrease_gini = importance_scores[, "MeanDecreaseGini"],
    stringsAsFactors = FALSE
  )
  
  # Нормализация важности
  feature_importance$normalized_importance <- 
    feature_importance$mean_decrease_gini / sum(feature_importance$mean_decrease_gini)
  
  # Отбор фичей по порогу
  selected_features <- feature_importance[
    feature_importance$normalized_importance >= importance_threshold, "feature"
  ]
  
  feature_importance <- feature_importance[order(feature_importance$normalized_importance, decreasing = TRUE), ]
  
  return(list(
    selected_features = selected_features,
    feature_importance = feature_importance,
    model = rf_model,
    threshold_used = importance_threshold
  ))
}

# ==============================================================================
# 5. КОМПЛЕКСНЫЙ ОТБОР ФИЧЕЙ
# ==============================================================================

#' Комплексный отбор фичей с множественными критериями
#' @param data датафрейм с фичами
#' @param target_name название целевой переменной
#' @param feature_vars список переменных для отбора
#' @param iv_threshold минимальный порог IV
#' @param correlation_threshold порог корреляции
#' @param lasso_alpha параметр LASSO
#' @param rf_importance_threshold порог важности RF
comprehensive_feature_selection <- function(data, target_name, feature_vars,
                                           iv_threshold = 0.02,
                                           correlation_threshold = 0.9,
                                           lasso_alpha = 1,
                                           rf_importance_threshold = 0.001) {
  
  cat("Начинаем комплексный отбор фичей...\n")
  
  # 1. Отбор по IV
  cat("1. Отбор по информационной ценности...\n")
  iv_result <- select_features_by_iv(data, target_name, iv_threshold)
  features_after_iv <- iv_result$selected_features
  cat("   Осталось фичей после IV отбора:", length(features_after_iv), "\n")
  
  # 2. Удаление коррелированных фичей
  cat("2. Удаление коррелированных фичей...\n")
  cor_result <- remove_correlated_features(data, features_after_iv, 
                                          correlation_threshold, target_name, "iv_based")
  features_after_cor <- cor_result$remaining_features
  cat("   Осталось фичей после удаления корреляций:", length(features_after_cor), "\n")
  
  # 3. LASSO отбор
  cat("3. LASSO отбор фичей...\n")
  lasso_result <- lasso_feature_selection(data, target_name, features_after_cor, lasso_alpha)
  features_after_lasso <- lasso_result$selected_features
  cat("   Осталось фичей после LASSO:", length(features_after_lasso), "\n")
  
  # 4. Random Forest отбор
  cat("4. Random Forest отбор фичей...\n")
  rf_result <- rf_feature_selection(data, target_name, features_after_cor, rf_importance_threshold)
  features_after_rf <- rf_result$selected_features
  cat("   Осталось фичей после RF:", length(features_after_rf), "\n")
  
  # 5. Пересечение методов
  final_features <- intersect(features_after_lasso, features_after_rf)
  cat("5. Финальное пересечение LASSO и RF фичей:", length(final_features), "\n")
  
  # Создание итогового рейтинга фичей
  feature_ranking <- data.frame(
    feature = final_features,
    stringsAsFactors = FALSE
  )
  
  # Добавляем метрики
  for (feat in final_features) {
    # IV score
    if (feat %in% iv_result$iv_scores$variable) {
      feature_ranking[feature_ranking$feature == feat, "iv_score"] <- 
        iv_result$iv_scores[iv_result$iv_scores$variable == feat, "iv"]
    }
    
    # LASSO coefficient
    if (feat %in% lasso_result$feature_importance$feature) {
      feature_ranking[feature_ranking$feature == feat, "lasso_coef"] <- 
        lasso_result$feature_importance[lasso_result$feature_importance$feature == feat, "abs_coefficient"]
    }
    
    # RF importance
    if (feat %in% rf_result$feature_importance$feature) {
      feature_ranking[feature_ranking$feature == feat, "rf_importance"] <- 
        rf_result$feature_importance[rf_result$feature_importance$feature == feat, "normalized_importance"]
    }
  }
  
  # Общий скор (нормализованная сумма)
  feature_ranking$iv_score[is.na(feature_ranking$iv_score)] <- 0
  feature_ranking$lasso_coef[is.na(feature_ranking$lasso_coef)] <- 0
  feature_ranking$rf_importance[is.na(feature_ranking$rf_importance)] <- 0
  
  feature_ranking$combined_score <- 
    scale(feature_ranking$iv_score)[,1] + 
    scale(feature_ranking$lasso_coef)[,1] + 
    scale(feature_ranking$rf_importance)[,1]
  
  feature_ranking <- feature_ranking[order(feature_ranking$combined_score, decreasing = TRUE), ]
  
  cat("\nКомплексный отбор завершен!\n")
  cat("Финальное количество фичей:", nrow(feature_ranking), "\n\n")
  
  return(list(
    final_features = feature_ranking$feature,
    feature_ranking = feature_ranking,
    iv_result = iv_result,
    correlation_result = cor_result,
    lasso_result = lasso_result,
    rf_result = rf_result,
    selection_summary = data.frame(
      step = c("Исходные", "После IV", "После корреляций", "После LASSO", "После RF", "Финальные"),
      count = c(length(feature_vars), length(features_after_iv), length(features_after_cor), 
               length(features_after_lasso), length(features_after_rf), length(final_features))
    )
  ))
}

# ==============================================================================
# 6. ВАЛИДАЦИЯ СТАБИЛЬНОСТИ ФИЧЕЙ
# ==============================================================================

#' Валидация стабильности фичей через PSI (Population Stability Index)
#' @param train_data обучающие данные
#' @param test_data валидационные данные
#' @param feature_vars список фичей для проверки
#' @param psi_threshold максимально допустимый PSI (по умолчанию 0.2)
validate_feature_stability <- function(train_data, test_data, feature_vars, psi_threshold = 0.2) {
  
  psi_results <- data.frame(
    feature = character(),
    psi = numeric(),
    stability = character(),
    stringsAsFactors = FALSE
  )
  
  for (var in feature_vars) {
    if (var %in% names(train_data) && var %in% names(test_data)) {
      
      # Удаляем пропуски
      train_vals <- train_data[[var]][!is.na(train_data[[var]])]
      test_vals <- test_data[[var]][!is.na(test_data[[var]])]
      
      if (length(train_vals) > 10 && length(test_vals) > 10) {
        
        # Создаем бины на основе обучающей выборки
        breaks <- quantile(train_vals, probs = seq(0, 1, 0.1), na.rm = TRUE)
        breaks <- unique(breaks)
        
        # Считаем распределения
        train_bins <- cut(train_vals, breaks, include.lowest = TRUE)
        test_bins <- cut(test_vals, breaks, include.lowest = TRUE)
        
        train_dist <- table(train_bins) / length(train_vals)
        test_dist <- table(test_bins) / length(test_vals)
        
        # Убеждаемся, что все бины представлены
        all_bins <- names(train_dist)
        test_dist_aligned <- test_dist[all_bins]
        test_dist_aligned[is.na(test_dist_aligned)] <- 0.001  # Малое значение для пустых бинов
        
        # Расчет PSI
        psi <- sum((test_dist_aligned - train_dist) * log(test_dist_aligned / train_dist))
        
        # Оценка стабильности
        stability <- if (psi < 0.1) "Стабильная" else
                    if (psi < 0.2) "Средняя" else "Нестабильная"
        
        psi_results <- rbind(psi_results, data.frame(
          feature = var,
          psi = psi,
          stability = stability,
          stringsAsFactors = FALSE
        ))
      }
    }
  }
  
  # Фильтрация стабильных фичей
  stable_features <- psi_results[psi_results$psi <= psi_threshold, "feature"]
  
  psi_results <- psi_results[order(psi_results$psi), ]
  
  return(list(
    stable_features = stable_features,
    psi_results = psi_results,
    unstable_count = sum(psi_results$psi > psi_threshold),
    threshold_used = psi_threshold
  ))
}

# ==============================================================================
# 7. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ОТБОРА
# ==============================================================================

#' Создание графиков для анализа отбора фичей
#' @param selection_result результат комплексного отбора фичей
plot_feature_selection <- function(selection_result) {
  
  # График 1: Сводка по этапам отбора
  p1 <- ggplot(selection_result$selection_summary, aes(x = step, y = count)) +
    geom_bar(stat = "identity", fill = "steelblue", alpha = 0.7) +
    geom_text(aes(label = count), vjust = -0.3) +
    theme_minimal() +
    labs(title = "Количество фичей на каждом этапе отбора",
         x = "Этап отбора", y = "Количество фичей") +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
  
  # График 2: Топ-20 фичей по IV
  top_iv <- head(selection_result$iv_result$iv_scores, 20)
  p2 <- ggplot(top_iv, aes(x = reorder(variable, iv), y = iv)) +
    geom_bar(stat = "identity", fill = "darkgreen", alpha = 0.7) +
    coord_flip() +
    theme_minimal() +
    labs(title = "Топ-20 фичей по информационной ценности (IV)",
         x = "Фичи", y = "IV")
  
  # График 3: Корреляционная матрица (топ фичей)
  if (length(selection_result$final_features) > 1) {
    final_features <- head(selection_result$final_features, 15)  # Ограничиваем для читаемости
    cor_data <- selection_result$correlation_result$correlation_matrix[final_features, final_features]
    
    # Преобразуем в формат для ggplot
    cor_melted <- reshape2::melt(cor_data)
    
    p3 <- ggplot(cor_melted, aes(x = Var1, y = Var2, fill = value)) +
      geom_tile() +
      scale_fill_gradient2(low = "blue", high = "red", mid = "white", 
                          midpoint = 0, limit = c(-1,1), space = "Lab",
                          name="Корреляция") +
      theme_minimal() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
      labs(title = "Корреляционная матрица финальных фичей",
           x = "", y = "")
  } else {
    p3 <- ggplot() + 
      annotate("text", x = 0.5, y = 0.5, label = "Недостаточно фичей для корреляционной матрицы") +
      theme_void()
  }
  
  # График 4: Распределение важности фичей
  if (nrow(selection_result$feature_ranking) > 0) {
    top_ranking <- head(selection_result$feature_ranking, 15)
    p4 <- ggplot(top_ranking, aes(x = reorder(feature, combined_score), y = combined_score)) +
      geom_bar(stat = "identity", fill = "purple", alpha = 0.7) +
      coord_flip() +
      theme_minimal() +
      labs(title = "Финальный рейтинг фичей (комбинированный скор)",
           x = "Фичи", y = "Комбинированный скор")
  } else {
    p4 <- ggplot() + 
      annotate("text", x = 0.5, y = 0.5, label = "Нет данных для рейтинга") +
      theme_void()
  }
  
  # Объединение графиков
  grid.arrange(p1, p2, p3, p4, ncol = 2)
}

cat("Модуль feature_selection_utils.R загружен успешно!\n")
cat("Доступные функции:\n")
cat("- select_features_by_iv(): отбор по IV\n")
cat("- remove_correlated_features(): удаление коррелированных фичей\n")
cat("- lasso_feature_selection(): LASSO отбор\n")
cat("- rf_feature_selection(): Random Forest отбор\n")
cat("- comprehensive_feature_selection(): комплексный отбор\n")
cat("- validate_feature_stability(): валидация стабильности через PSI\n")
cat("- plot_feature_selection(): визуализация результатов\n")