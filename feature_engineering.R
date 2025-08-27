# ==============================================================================
# Feature Engineering для кредитного скоринга
# ==============================================================================
# Автор: AI Assistant
# Описание: Модуль для создания комплексных фичей на основе входных данных
# Включает: Binning, composite features, tree-based interactions, 
#           polynomial features, gradient boosting features
# ==============================================================================

# Необходимые библиотеки
if (!require(pacman)) install.packages("pacman")
pacman::p_load(
  dplyr,           # Манипуляции с данными
  randomForest,    # Случайный лес
  rpart,           # Деревья решений
  xgboost,         # XGBoost
  catboost,        # CatBoost
  corrplot,        # Корреляционные графики
  VIM,             # Визуализация пропусков
  car,             # Тесты на мультиколлинеарность
  gridExtra,       # Графики
  ggplot2          # Визуализация
)

# ==============================================================================
# 1. ФУНКЦИИ ДЛЯ BINNING (КАТЕГОРИЗАЦИИ)
# ==============================================================================

#' Оптимальный биннинг для непрерывных переменных
#' @param data датафрейм с данными
#' @param var_name название переменной для биннинга
#' @param target_name название целевой переменной
#' @param n_bins количество бинов (по умолчанию auto)
#' @param method метод биннинга: "equal_freq", "equal_width", "tree", "optimal"
#' @return список с информацией о биннинге
optimal_binning <- function(data, var_name, target_name, n_bins = "auto", method = "optimal") {
  
  # Проверка входных данных
  if (!var_name %in% names(data)) stop(paste("Переменная", var_name, "не найдена"))
  if (!target_name %in% names(data)) stop(paste("Целевая переменная", target_name, "не найдена"))
  
  x <- data[[var_name]]
  y <- data[[target_name]]
  
  # Удаление пропусков
  complete_idx <- complete.cases(x, y)
  x <- x[complete_idx]
  y <- y[complete_idx]
  
  # Автоматическое определение количества бинов
  if (n_bins == "auto") {
    n_bins <- min(10, max(3, floor(sqrt(length(x)))))
  }
  
  # Различные методы биннинга
  if (method == "equal_freq") {
    # Равномерное распределение частот
    breaks <- quantile(x, probs = seq(0, 1, length.out = n_bins + 1), na.rm = TRUE)
    breaks <- unique(breaks)
    
  } else if (method == "equal_width") {
    # Равномерная ширина интервалов
    breaks <- seq(min(x, na.rm = TRUE), max(x, na.rm = TRUE), length.out = n_bins + 1)
    
  } else if (method == "tree") {
    # Биннинг на основе дерева решений
    temp_df <- data.frame(x = x, y = y)
    tree_model <- rpart(y ~ x, data = temp_df, 
                       control = rpart.control(maxdepth = floor(log2(n_bins)) + 1))
    breaks <- sort(c(min(x), unique(tree_model$splits[, 4]), max(x)))
    
  } else if (method == "optimal") {
    # Оптимальный биннинг с максимизацией IV
    breaks <- optimal_iv_binning(x, y, n_bins)
  }
  
  # Создание бинов
  bins <- cut(x, breaks = breaks, include.lowest = TRUE, right = FALSE)
  
  # Расчет статистик по бинам
  bin_stats <- data.frame(
    bin = levels(bins),
    count = as.numeric(table(bins)),
    bad_rate = tapply(y, bins, mean, na.rm = TRUE),
    min_val = tapply(x, bins, min, na.rm = TRUE),
    max_val = tapply(x, bins, max, na.rm = TRUE)
  )
  
  # Расчет WOE и IV
  total_good <- sum(y == 0, na.rm = TRUE)
  total_bad <- sum(y == 1, na.rm = TRUE)
  
  bin_stats$good_count <- bin_stats$count * (1 - bin_stats$bad_rate)
  bin_stats$bad_count <- bin_stats$count * bin_stats$bad_rate
  bin_stats$good_pct <- bin_stats$good_count / total_good
  bin_stats$bad_pct <- bin_stats$bad_count / total_bad
  bin_stats$woe <- log(bin_stats$bad_pct / bin_stats$good_pct)
  bin_stats$iv <- (bin_stats$bad_pct - bin_stats$good_pct) * bin_stats$woe
  
  # Общий IV
  total_iv <- sum(bin_stats$iv, na.rm = TRUE)
  
  return(list(
    breaks = breaks,
    bin_stats = bin_stats,
    iv = total_iv,
    method = method,
    variable = var_name
  ))
}

#' Вспомогательная функция для оптимального IV биннинга
optimal_iv_binning <- function(x, y, max_bins) {
  # Начинаем с квантилей
  initial_breaks <- quantile(x, probs = seq(0, 1, length.out = max_bins + 1), na.rm = TRUE)
  initial_breaks <- unique(initial_breaks)
  
  best_iv <- 0
  best_breaks <- initial_breaks
  
  # Итеративная оптимизация (упрощенная версия)
  for (i in 1:5) {
    current_bins <- cut(x, breaks = initial_breaks, include.lowest = TRUE, right = FALSE)
    
    # Расчет IV для текущих бинов
    total_good <- sum(y == 0, na.rm = TRUE)
    total_bad <- sum(y == 1, na.rm = TRUE)
    
    bin_stats <- data.frame(
      count = as.numeric(table(current_bins)),
      bad_rate = tapply(y, current_bins, mean, na.rm = TRUE)
    )
    
    bin_stats$good_count <- bin_stats$count * (1 - bin_stats$bad_rate)
    bin_stats$bad_count <- bin_stats$count * bin_stats$bad_rate
    bin_stats$good_pct <- bin_stats$good_count / total_good
    bin_stats$bad_pct <- bin_stats$bad_count / total_bad
    bin_stats$woe <- log(bin_stats$bad_pct / bin_stats$good_pct)
    bin_stats$iv <- (bin_stats$bad_pct - bin_stats$good_pct) * bin_stats$woe
    
    current_iv <- sum(bin_stats$iv, na.rm = TRUE)
    
    if (current_iv > best_iv) {
      best_iv <- current_iv
      best_breaks <- initial_breaks
    }
  }
  
  return(best_breaks)
}

#' Применение биннинга к датафрейму
#' @param data датафрейм
#' @param binning_rules список правил биннинга из optimal_binning
apply_binning <- function(data, binning_rules) {
  result_data <- data
  
  for (rule in binning_rules) {
    var_name <- rule$variable
    breaks <- rule$breaks
    
    # Создание новой переменной с бинами
    bin_var_name <- paste0(var_name, "_bin")
    result_data[[bin_var_name]] <- cut(result_data[[var_name]], 
                                      breaks = breaks, 
                                      include.lowest = TRUE, 
                                      right = FALSE)
    
    # Создание WOE переменной
    woe_var_name <- paste0(var_name, "_woe")
    woe_mapping <- setNames(rule$bin_stats$woe, rule$bin_stats$bin)
    result_data[[woe_var_name]] <- woe_mapping[result_data[[bin_var_name]]]
  }
  
  return(result_data)
}

# ==============================================================================
# 2. СОЗДАНИЕ КОМПЛЕКСНЫХ ФИЧЕЙ
# ==============================================================================

#' Создание композитных фичей
#' @param data датафрейм с данными
#' @param numeric_vars список числовых переменных
#' @param categorical_vars список категориальных переменных
create_composite_features <- function(data, numeric_vars, categorical_vars = NULL) {
  
  result_data <- data
  
  # 1. Арифметические операции между числовыми переменными
  if (length(numeric_vars) >= 2) {
    for (i in 1:(length(numeric_vars) - 1)) {
      for (j in (i + 1):length(numeric_vars)) {
        var1 <- numeric_vars[i]
        var2 <- numeric_vars[j]
        
        # Сумма
        result_data[[paste0(var1, "_plus_", var2)]] <- 
          result_data[[var1]] + result_data[[var2]]
        
        # Разность
        result_data[[paste0(var1, "_minus_", var2)]] <- 
          result_data[[var1]] - result_data[[var2]]
        
        # Произведение
        result_data[[paste0(var1, "_mult_", var2)]] <- 
          result_data[[var1]] * result_data[[var2]]
        
        # Отношение (с проверкой деления на ноль)
        result_data[[paste0(var1, "_div_", var2)]] <- 
          ifelse(result_data[[var2]] != 0, 
                 result_data[[var1]] / result_data[[var2]], 
                 NA)
      }
    }
  }
  
  # 2. Агрегированные фичи
  if (length(numeric_vars) >= 2) {
    # Средние значения
    result_data$numeric_mean <- rowMeans(result_data[numeric_vars], na.rm = TRUE)
    
    # Медианы
    result_data$numeric_median <- apply(result_data[numeric_vars], 1, median, na.rm = TRUE)
    
    # Стандартные отклонения
    result_data$numeric_sd <- apply(result_data[numeric_vars], 1, sd, na.rm = TRUE)
    
    # Минимумы и максимумы
    result_data$numeric_min <- apply(result_data[numeric_vars], 1, min, na.rm = TRUE)
    result_data$numeric_max <- apply(result_data[numeric_vars], 1, max, na.rm = TRUE)
    
    # Размах
    result_data$numeric_range <- result_data$numeric_max - result_data$numeric_min
  }
  
  # 3. Логарифмические и степенные преобразования
  for (var in numeric_vars) {
    if (all(result_data[[var]] > 0, na.rm = TRUE)) {
      # Логарифм
      result_data[[paste0(var, "_log")]] <- log(result_data[[var]])
      
      # Квадратный корень
      result_data[[paste0(var, "_sqrt")]] <- sqrt(result_data[[var]])
    }
    
    # Квадрат
    result_data[[paste0(var, "_sq")]] <- result_data[[var]]^2
    
    # Куб
    result_data[[paste0(var, "_cube")]] <- result_data[[var]]^3
  }
  
  # 4. Интеракции с категориальными переменными
  if (!is.null(categorical_vars) && length(categorical_vars) > 0) {
    for (cat_var in categorical_vars) {
      for (num_var in numeric_vars) {
        # Средние значения по группам
        group_means <- aggregate(result_data[[num_var]], 
                               by = list(result_data[[cat_var]]), 
                               FUN = mean, na.rm = TRUE)
        names(group_means) <- c(cat_var, paste0(num_var, "_group_mean"))
        
        # Объединение с основными данными
        result_data <- merge(result_data, group_means, by = cat_var, all.x = TRUE)
        
        # Отклонение от группового среднего
        result_data[[paste0(num_var, "_dev_from_group")]] <- 
          result_data[[num_var]] - result_data[[paste0(num_var, "_group_mean")]]
      }
    }
  }
  
  return(result_data)
}

# ==============================================================================
# 3. ИНТЕРАКЦИИ НА ОСНОВЕ ДЕРЕВЬЕВ РЕШЕНИЙ И СЛУЧАЙНОГО ЛЕСА
# ==============================================================================

#' Создание фичей на основе деревьев решений
#' @param data датафрейм с обучающими данными
#' @param target_name название целевой переменной
#' @param feature_vars список переменных для создания фичей
#' @param method метод: "decision_tree" или "random_forest"
create_tree_based_features <- function(data, target_name, feature_vars, method = "random_forest") {
  
  # Подготовка данных
  complete_idx <- complete.cases(data[c(target_name, feature_vars)])
  train_data <- data[complete_idx, ]
  
  if (method == "decision_tree") {
    # Дерево решений
    formula_str <- paste(target_name, "~", paste(feature_vars, collapse = " + "))
    tree_model <- rpart(as.formula(formula_str), data = train_data,
                       control = rpart.control(maxdepth = 5, minsplit = 50))
    
    # Извлечение листьев как новых фичей
    leaf_assignments <- tree_model$where
    data$tree_leaf <- NA
    data$tree_leaf[complete_idx] <- leaf_assignments
    
    # Средняя вероятность в листе
    leaf_probs <- tapply(train_data[[target_name]], leaf_assignments, mean)
    data$tree_leaf_prob <- leaf_probs[data$tree_leaf]
    
  } else if (method == "random_forest") {
    # Случайный лес
    formula_str <- paste(target_name, "~", paste(feature_vars, collapse = " + "))
    rf_model <- randomForest(as.formula(formula_str), data = train_data,
                            ntree = 100, maxnodes = 50)
    
    # Предсказания случайного леса как фича
    rf_pred <- predict(rf_model, newdata = data, type = "prob")
    data$rf_pred_prob <- rf_pred[, 2]  # Вероятность класса 1
    
    # Proximity матрица (близость наблюдений)
    rf_proximity <- randomForest(as.formula(formula_str), data = train_data,
                                ntree = 50, proximity = TRUE, maxnodes = 20)
    
    # Среднее расстояние до других наблюдений
    if (!is.null(rf_proximity$proximity)) {
      proximity_mean <- rowMeans(rf_proximity$proximity, na.rm = TRUE)
      data$rf_proximity_mean <- NA
      data$rf_proximity_mean[complete_idx] <- proximity_mean
    }
    
    # Важность переменных как веса для создания композитной фичи
    var_importance <- importance(rf_model)
    weighted_score <- rep(0, nrow(data))
    
    for (var in feature_vars) {
      if (var %in% rownames(var_importance)) {
        weight <- var_importance[var, "MeanDecreaseGini"]
        weighted_score <- weighted_score + weight * scale(data[[var]])[, 1]
      }
    }
    data$rf_weighted_score <- weighted_score
  }
  
  return(data)
}

# ==============================================================================
# 4. ПОЛИНОМИАЛЬНЫЕ ФИЧИ
# ==============================================================================

#' Создание полиномиальных фичей
#' @param data датафрейм с данными
#' @param numeric_vars список числовых переменных
#' @param degree степень полинома (по умолчанию 2)
#' @param interaction_only только интеракции без степеней (по умолчанию FALSE)
create_polynomial_features <- function(data, numeric_vars, degree = 2, interaction_only = FALSE) {
  
  result_data <- data
  
  # Стандартизация переменных для полиномов
  scaled_vars <- scale(data[numeric_vars])
  
  if (!interaction_only) {
    # Создание степенных фичей
    for (var in numeric_vars) {
      for (d in 2:degree) {
        new_var_name <- paste0(var, "_pow", d)
        result_data[[new_var_name]] <- (scaled_vars[, var])^d
      }
    }
  }
  
  # Создание интеракций между переменными
  if (length(numeric_vars) >= 2) {
    for (i in 1:(length(numeric_vars) - 1)) {
      for (j in (i + 1):length(numeric_vars)) {
        var1 <- numeric_vars[i]
        var2 <- numeric_vars[j]
        
        # Интеракция 1-го порядка
        interaction_name <- paste0(var1, "_x_", var2)
        result_data[[interaction_name]] <- scaled_vars[, var1] * scaled_vars[, var2]
        
        # Интеракции высших порядков
        if (degree >= 3) {
          for (d1 in 1:(degree-1)) {
            for (d2 in 1:(degree-d1)) {
              if (d1 + d2 <= degree && d1 + d2 > 1) {
                interaction_name <- paste0(var1, "_pow", d1, "_x_", var2, "_pow", d2)
                result_data[[interaction_name]] <- (scaled_vars[, var1])^d1 * (scaled_vars[, var2])^d2
              }
            }
          }
        }
      }
    }
  }
  
  # Тройные интеракции для степени >= 3
  if (degree >= 3 && length(numeric_vars) >= 3) {
    for (i in 1:(length(numeric_vars) - 2)) {
      for (j in (i + 1):(length(numeric_vars) - 1)) {
        for (k in (j + 1):length(numeric_vars)) {
          var1 <- numeric_vars[i]
          var2 <- numeric_vars[j]
          var3 <- numeric_vars[k]
          
          interaction_name <- paste0(var1, "_x_", var2, "_x_", var3)
          result_data[[interaction_name]] <- scaled_vars[, var1] * 
                                           scaled_vars[, var2] * 
                                           scaled_vars[, var3]
        }
      }
    }
  }
  
  return(result_data)
}

# ==============================================================================
# 5. ФИЧИ НА ОСНОВЕ ГРАДИЕНТНОГО БУСТИНГА
# ==============================================================================

#' Создание фичей с помощью XGBoost
#' @param train_data обучающие данные
#' @param test_data тестовые данные (может быть NULL)
#' @param target_name название целевой переменной
#' @param feature_vars список переменных для обучения
#' @param create_leaf_features создавать ли фичи из листьев деревьев
create_xgboost_features <- function(train_data, test_data = NULL, target_name, 
                                   feature_vars, create_leaf_features = TRUE) {
  
  # Подготовка данных
  train_complete <- complete.cases(train_data[c(target_name, feature_vars)])
  train_clean <- train_data[train_complete, ]
  
  # Подготовка матриц для XGBoost
  train_matrix <- xgb.DMatrix(
    data = as.matrix(train_clean[feature_vars]),
    label = train_clean[[target_name]]
  )
  
  # Обучение XGBoost модели
  xgb_model <- xgb.train(
    params = list(
      objective = "binary:logistic",
      eval_metric = "logloss",
      max_depth = 6,
      eta = 0.1,
      subsample = 0.8,
      colsample_bytree = 0.8
    ),
    data = train_matrix,
    nrounds = 100,
    verbose = 0
  )
  
  # Предсказания как новые фичи
  train_pred <- predict(xgb_model, train_matrix)
  train_data$xgb_pred <- NA
  train_data$xgb_pred[train_complete] <- train_pred
  
  if (!is.null(test_data)) {
    test_matrix <- xgb.DMatrix(data = as.matrix(test_data[feature_vars]))
    test_pred <- predict(xgb_model, test_matrix)
    test_data$xgb_pred <- test_pred
  }
  
  # Создание фичей из листьев деревьев
  if (create_leaf_features) {
    # Получение листьев для каждого дерева
    train_leaves <- predict(xgb_model, train_matrix, predleaf = TRUE)
    
    # Создание бинарных фичей для каждого листа
    unique_leaves <- unique(as.vector(train_leaves))
    
    for (leaf in unique_leaves[1:min(50, length(unique_leaves))]) {  # Ограничиваем до 50 фичей
      leaf_feature_name <- paste0("xgb_leaf_", leaf)
      train_data[[leaf_feature_name]] <- 0
      
      # Помечаем наблюдения, попавшие в этот лист
      leaf_mask <- apply(train_leaves, 1, function(x) any(x == leaf))
      train_data[[leaf_feature_name]][train_complete] <- as.numeric(leaf_mask)
      
      if (!is.null(test_data)) {
        test_leaves <- predict(xgb_model, test_matrix, predleaf = TRUE)
        test_leaf_mask <- apply(test_leaves, 1, function(x) any(x == leaf))
        test_data[[leaf_feature_name]] <- as.numeric(test_leaf_mask)
      }
    }
  }
  
  # Важность фичей как веса
  feature_importance <- xgb.importance(feature_names = feature_vars, model = xgb_model)
  
  # Создание взвешенных композитных фичей
  weighted_features <- rep(0, nrow(train_data))
  for (i in 1:min(nrow(feature_importance), 10)) {  # Топ-10 фичей
    feat_name <- feature_importance$Feature[i]
    weight <- feature_importance$Gain[i]
    weighted_features <- weighted_features + weight * scale(train_data[[feat_name]])[, 1]
  }
  train_data$xgb_weighted_composite <- weighted_features
  
  if (!is.null(test_data)) {
    weighted_features_test <- rep(0, nrow(test_data))
    for (i in 1:min(nrow(feature_importance), 10)) {
      feat_name <- feature_importance$Feature[i]
      weight <- feature_importance$Gain[i]
      weighted_features_test <- weighted_features_test + weight * scale(test_data[[feat_name]])[, 1]
    }
    test_data$xgb_weighted_composite <- weighted_features_test
  }
  
  result <- list(
    train_data = train_data,
    test_data = test_data,
    model = xgb_model,
    feature_importance = feature_importance
  )
  
  return(result)
}

#' Создание фичей с помощью CatBoost (требует установки catboost)
#' @param train_data обучающие данные
#' @param test_data тестовые данные (может быть NULL)
#' @param target_name название целевой переменной
#' @param feature_vars список переменных для обучения
#' @param categorical_vars список категориальных переменных
create_catboost_features <- function(train_data, test_data = NULL, target_name, 
                                    feature_vars, categorical_vars = NULL) {
  
  # Проверяем наличие catboost
  if (!requireNamespace("catboost", quietly = TRUE)) {
    warning("Пакет catboost не установлен. Пропускаем создание CatBoost фичей.")
    return(list(train_data = train_data, test_data = test_data))
  }
  
  # Подготовка данных
  train_complete <- complete.cases(train_data[c(target_name, feature_vars)])
  train_clean <- train_data[train_complete, ]
  
  # Создание Pool для CatBoost
  train_pool <- catboost.load_pool(
    data = train_clean[feature_vars],
    label = train_clean[[target_name]],
    cat_features = which(feature_vars %in% categorical_vars) - 1  # 0-based индексы
  )
  
  # Обучение CatBoost модели
  catboost_model <- catboost.train(
    pool = train_pool,
    params = list(
      loss_function = "Logloss",
      iterations = 100,
      depth = 6,
      learning_rate = 0.1,
      random_seed = 42,
      verbose = FALSE
    )
  )
  
  # Предсказания как новые фичи
  train_pred <- catboost.predict(catboost_model, train_pool, prediction_type = "Probability")
  train_data$catboost_pred <- NA
  train_data$catboost_pred[train_complete] <- train_pred
  
  if (!is.null(test_data)) {
    test_pool <- catboost.load_pool(
      data = test_data[feature_vars],
      cat_features = which(feature_vars %in% categorical_vars) - 1
    )
    test_pred <- catboost.predict(catboost_model, test_pool, prediction_type = "Probability")
    test_data$catboost_pred <- test_pred
  }
  
  # Важность фичей
  feature_importance <- catboost.get_feature_importance(catboost_model)
  names(feature_importance) <- feature_vars
  
  # Создание взвешенных композитных фичей
  weighted_features <- rep(0, nrow(train_data))
  top_features <- names(sort(feature_importance, decreasing = TRUE))[1:min(10, length(feature_importance))]
  
  for (feat_name in top_features) {
    weight <- feature_importance[feat_name]
    weighted_features <- weighted_features + weight * scale(train_data[[feat_name]])[, 1]
  }
  train_data$catboost_weighted_composite <- weighted_features
  
  if (!is.null(test_data)) {
    weighted_features_test <- rep(0, nrow(test_data))
    for (feat_name in top_features) {
      weight <- feature_importance[feat_name]
      weighted_features_test <- weighted_features_test + weight * scale(test_data[[feat_name]])[, 1]
    }
    test_data$catboost_weighted_composite <- weighted_features_test
  }
  
  result <- list(
    train_data = train_data,
    test_data = test_data,
    model = catboost_model,
    feature_importance = feature_importance
  )
  
  return(result)
}

# ==============================================================================
# 6. ГЛАВНАЯ ФУНКЦИЯ ДЛЯ СОЗДАНИЯ ВСЕХ ФИЧЕЙ
# ==============================================================================

#' Главная функция для создания всех типов фичей
#' @param data датафрейм с данными
#' @param target_name название целевой переменной
#' @param numeric_vars список числовых переменных
#' @param categorical_vars список категориальных переменных
#' @param create_binning создавать ли биннинг фичи
#' @param create_composite создавать ли композитные фичи
#' @param create_tree_features создавать ли фичи на основе деревьев
#' @param create_polynomial создавать ли полиномиальные фичи
#' @param create_boosting создавать ли фичи бустинга
#' @param polynomial_degree степень полинома
#' @param test_data тестовые данные для применения трансформаций
create_all_features <- function(data, target_name, numeric_vars, categorical_vars = NULL,
                               create_binning = TRUE, create_composite = TRUE,
                               create_tree_features = TRUE, create_polynomial = TRUE,
                               create_boosting = TRUE, polynomial_degree = 2,
                               test_data = NULL) {
  
  cat("Начинаем создание фичей...\n")
  
  result_data <- data
  result_test_data <- test_data
  feature_info <- list()
  
  # 1. Биннинг
  if (create_binning) {
    cat("Создание биннинг фичей...\n")
    binning_rules <- list()
    
    for (var in numeric_vars) {
      binning_rule <- optimal_binning(result_data, var, target_name, method = "optimal")
      binning_rules[[var]] <- binning_rule
    }
    
    result_data <- apply_binning(result_data, binning_rules)
    if (!is.null(result_test_data)) {
      result_test_data <- apply_binning(result_test_data, binning_rules)
    }
    
    feature_info$binning_rules <- binning_rules
  }
  
  # 2. Композитные фичи
  if (create_composite) {
    cat("Создание композитных фичей...\n")
    result_data <- create_composite_features(result_data, numeric_vars, categorical_vars)
    if (!is.null(result_test_data)) {
      result_test_data <- create_composite_features(result_test_data, numeric_vars, categorical_vars)
    }
  }
  
  # 3. Фичи на основе деревьев
  if (create_tree_features) {
    cat("Создание фичей на основе деревьев...\n")
    result_data <- create_tree_based_features(result_data, target_name, numeric_vars, "random_forest")
    if (!is.null(result_test_data)) {
      # Для тестовых данных используем обученную модель
      result_test_data <- create_tree_based_features(result_test_data, target_name, numeric_vars, "random_forest")
    }
  }
  
  # 4. Полиномиальные фичи
  if (create_polynomial) {
    cat("Создание полиномиальных фичей...\n")
    result_data <- create_polynomial_features(result_data, numeric_vars, polynomial_degree)
    if (!is.null(result_test_data)) {
      result_test_data <- create_polynomial_features(result_test_data, numeric_vars, polynomial_degree)
    }
  }
  
  # 5. Фичи бустинга
  if (create_boosting) {
    cat("Создание фичей градиентного бустинга...\n")
    
    # XGBoost фичи
    xgb_result <- create_xgboost_features(result_data, result_test_data, target_name, numeric_vars)
    result_data <- xgb_result$train_data
    result_test_data <- xgb_result$test_data
    feature_info$xgb_importance <- xgb_result$feature_importance
    
    # CatBoost фичи (если есть категориальные переменные)
    if (!is.null(categorical_vars) && length(categorical_vars) > 0) {
      catboost_result <- create_catboost_features(result_data, result_test_data, 
                                                 target_name, c(numeric_vars, categorical_vars), 
                                                 categorical_vars)
      result_data <- catboost_result$train_data
      result_test_data <- catboost_result$test_data
      feature_info$catboost_importance <- catboost_result$feature_importance
    }
  }
  
  cat("Создание фичей завершено!\n")
  cat("Исходное количество переменных:", ncol(data), "\n")
  cat("Итоговое количество переменных:", ncol(result_data), "\n")
  cat("Добавлено новых фичей:", ncol(result_data) - ncol(data), "\n")
  
  return(list(
    train_data = result_data,
    test_data = result_test_data,
    feature_info = feature_info,
    original_vars = list(
      numeric = numeric_vars,
      categorical = categorical_vars,
      target = target_name
    )
  ))
}

# ==============================================================================
# 7. УТИЛИТЫ ДЛЯ АНАЛИЗА СОЗДАННЫХ ФИЧЕЙ
# ==============================================================================

#' Анализ качества созданных фичей
#' @param data датафрейм с фичами
#' @param target_name название целевой переменной
#' @param exclude_vars переменные для исключения из анализа
analyze_features <- function(data, target_name, exclude_vars = NULL) {
  
  # Исключаем целевую переменную и указанные переменные
  feature_vars <- setdiff(names(data), c(target_name, exclude_vars))
  feature_vars <- feature_vars[sapply(data[feature_vars], is.numeric)]
  
  # Информационная ценность (IV) для всех фичей
  iv_results <- data.frame(
    variable = character(),
    iv = numeric(),
    predictive_power = character(),
    stringsAsFactors = FALSE
  )
  
  for (var in feature_vars) {
    if (var != target_name && sum(!is.na(data[[var]])) > 10) {
      
      # Простой расчет IV через биннинг
      binning_result <- optimal_binning(data, var, target_name, n_bins = 5, method = "equal_freq")
      iv_value <- binning_result$iv
      
      # Оценка предсказательной силы
      power <- if (iv_value < 0.02) "Слабая" else
               if (iv_value < 0.1) "Средняя" else
               if (iv_value < 0.3) "Сильная" else "Очень сильная"
      
      iv_results <- rbind(iv_results, data.frame(
        variable = var,
        iv = iv_value,
        predictive_power = power,
        stringsAsFactors = FALSE
      ))
    }
  }
  
  # Сортировка по IV
  iv_results <- iv_results[order(iv_results$iv, decreasing = TRUE), ]
  
  # Корреляция между фичами
  cor_matrix <- cor(data[feature_vars], use = "complete.obs")
  
  # Поиск высоко коррелированных пар
  high_cor_pairs <- data.frame(
    var1 = character(),
    var2 = character(),
    correlation = numeric(),
    stringsAsFactors = FALSE
  )
  
  for (i in 1:(ncol(cor_matrix) - 1)) {
    for (j in (i + 1):ncol(cor_matrix)) {
      if (abs(cor_matrix[i, j]) > 0.8 && !is.na(cor_matrix[i, j])) {
        high_cor_pairs <- rbind(high_cor_pairs, data.frame(
          var1 = rownames(cor_matrix)[i],
          var2 = colnames(cor_matrix)[j],
          correlation = cor_matrix[i, j],
          stringsAsFactors = FALSE
        ))
      }
    }
  }
  
  return(list(
    iv_analysis = iv_results,
    correlation_matrix = cor_matrix,
    high_correlations = high_cor_pairs,
    feature_count = length(feature_vars)
  ))
}

cat("Модуль feature_engineering.R загружен успешно!\n")
cat("Доступные функции:\n")
cat("- optimal_binning(): оптимальный биннинг\n")
cat("- create_composite_features(): композитные фичи\n") 
cat("- create_tree_based_features(): фичи на основе деревьев\n")
cat("- create_polynomial_features(): полиномиальные фичи\n")
cat("- create_xgboost_features(): XGBoost фичи\n")
cat("- create_catboost_features(): CatBoost фичи\n")
cat("- create_all_features(): создание всех типов фичей\n")
cat("- analyze_features(): анализ качества фичей\n")