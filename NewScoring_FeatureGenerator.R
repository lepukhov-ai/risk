library('readr')
library('lubridate')
library('dplyr')
library('data.table')
library('ggplot2')
library('stringr')
library('ggplot2')
library('catboost')
library('rsample')
library('scorecard')
library('ModelMetrics')
library('modelsummary')
library('tidypredict')
library('precrec')
library('caret')
library('tornado')
library('tidyverse')
library('bootStepAIC')

#all_loans <- read_csv('C:\\Users\\lepuk\\Downloads\\dwh_storage_327422_nc_sample_total_202507.csv')
all_loans <- read_csv('C:\\Users\\lepuk\\Downloads\\dwh_storage_327422_nc_sample_total_202507.csv')
glimpse(all_loans)

#Немного преобразуем DS
all_loans$M <- trunc.Date(all_loans$start_date, 'months')
loans <- all_loans %>% filter(M >= as.Date('2024-10-01'))
#loans <- loans %>% filter(M < as.Date('2025-04-01'))
df_loans <- loans %>% filter(MOB4 == 1)
#df_loans_oot <- df_loans %>% filter(SCORE_OLD > 0.441)
#df_loans <- df_loans %>% filter(SCORE_OLD <= 0.441)


#Parameters
target = 'NPL14_DPD1_MOB4'
id = 'loan_id'
loan_date = 'start_date'

#Убираем лишние столбцы
filter <- c("loan_id","user_id", "start_date", "MOB3", "MOB4", "NPL14_DPD1_MOB3", "SCORE_OLD", "days_order_start", 'city_id_rides', 'city_id_reg', 'M', 'gr_orders_amount_last_7days', 'city_nm_reg', 'hist_rating')



#ЭТАП ОБУЧЕНИЯ И ОТБОРА ФИЧЕЙ
baseline <- names(df_loans)[!(names(df_loans) %in% filter)]
df_loans <- df_loans[,baseline]


data_train <- df_loans
data_train = var_filter(data_train, y=c(target), lims = list(missing_rate = 0.90, identical_rate = 0.90, info_value = 0.02))
dt_list = split_df(data_train, y=target, ratios = c(0.7, 0.3), seed = 1488)
label_list = lapply(dt_list, function(x) x$NPL14_DPD1_MOB4)

bins = woebin(data_train, y=c(target),check_cate_num = FALSE)
dt_woe_list = lapply(dt_list, function(x) woebin_ply(x, bins))

#первая версия модели
m1 = glm(NPL14_DPD1_MOB4 ~ ., family = binomial(), data = dt_woe_list$train)

gini(dt_woe_list$train$NPL14_DPD1_MOB4,predict(m1, dt_woe_list$train)) 
gini(dt_woe_list$test$NPL14_DPD1_MOB4,predict(m1, dt_woe_list$test)) 

#LASSO FEATURES SELECTION
library(glmnet)

x <- model.matrix(as.formula(paste(target, '~ .')), data = dt_woe_list$train)[, -1]
y <- dt_woe_list$train$NPL14_DPD1_MOB4

#Подбор гиперпараметров
alphas <- seq(0, 1, by = 0.01)
cv_errors <- numeric(length(alphas))

for (i in seq_along(alphas)) {
  cv_model <- cv.glmnet(x, y, family = "binomial", alpha = alphas[i], nfolds = 10, type.measure = "auc")
  cv_errors[i] <- min(cv_model$cvm)  # минимальная ошибка
}

best_alpha <- alphas[which.min(cv_errors)]
cat("Оптимальный alpha:", best_alpha)

cv_elastic_net <- cv.glmnet(
  x = x, y = y,
  family = "binomial",
  alpha = best_alpha,   
  nfolds = 10,          # число фолдов кросс-валидации
  type.measure = "auc" 
)

# Оптимальное значение lambda (с минимальной ошибкой)
best_lambda <- cv_elastic_net$lambda.min

# Построение финальной модели
lasso_model <- glmnet(
  x = x, y = y,
  family = "binomial",
  alpha = best_alpha,
  lambda = best_lambda
)
#

lasso_model <- glmnet(x, y, alpha = best_alpha, lambda = best_lambda, family = "binomial")
selected <- coef(lasso_model)
selected <- selected[selected[,1] != 0, ]
selected_features <- names(selected)
selected_features <- selected_features[-1] #убираем (Intercept)"
selected_features <- sub("_woe$", "", selected_features)

dt_list = split_df(data_train %>% dplyr::select(c(selected_features, target)), y=target, ratios = c(0.7, 0.3), seed = 1488)
dt_woe_list = lapply(dt_list, function(x) woebin_ply(x, bins))


#CORRELATION CHECK, TRESHOLD CORR = 0.8
num_vars <- dt_woe_list$train %>% dplyr::select(where(is.numeric))
target_vars <- num_vars %>% dplyr::select(any_of(target))
#category_vars <- data_train %>% select(where(is.())) 
num_vars <- num_vars %>% mutate(across(where(is.numeric), ~ ifelse(is.na(.), median(., na.rm = TRUE), .)))
num_vars <- num_vars %>% dplyr::select(!(names(num_vars)[findLinearCombos(num_vars)$remove]))
num_vars <- num_vars %>% dplyr::select(!(names(num_vars)[findCorrelation(cor(num_vars), cutoff = 0.8)]))

#VIF CORRELATION CHECK
m1_1 = glm(NPL14_DPD1_MOB4 ~ ., family = binomial(), data = num_vars)
vifs <- vif(m1_1)
vifs <- vifs %>% filter(gvif > 5) %>% dplyr::select(variable)
num_vars <- num_vars %>% dplyr::select(!any_of(vifs$variable))

m1_1 = glm(NPL14_DPD1_MOB4 ~ ., family = binomial(), data = num_vars)
gini(num_vars$NPL14_DPD1_MOB4,predict(m1_1, num_vars)) 

selected_vifs <- coef(m1_1)
selected_features_vifs <- names(selected_vifs)
selected_features_vifs <- selected_features_vifs[-1] #убираем (Intercept)"
selected_features_vifs <- sub("_woe$", "", selected_features_vifs)

dt_list = split_df(data_train %>% dplyr::select(c(selected_features_vifs, target)), y=target, ratios = c(0.7, 0.3), seed = 1488)
dt_woe_list = lapply(dt_list, function(x) woebin_ply(x, bins))

m2_1 = glm(NPL14_DPD1_MOB4 ~ ., family = binomial(), data = dt_woe_list$train)

gini(dt_woe_list$train$NPL14_DPD1_MOB4,predict(m2_1, dt_woe_list$train)) 
gini(dt_woe_list$test$NPL14_DPD1_MOB4,predict(m2_1, dt_woe_list$test)) 


choose_B <- function(n_vars) {
  if (n_vars <= 20) {
    return(100)
  } else if (n_vars <= 50) {
    return(200)
  } else if (n_vars <= 100) {
    return(300)
  } else {
    return(500)
  }
}


boot2_1 <- boot.stepAIC(m2_1,dt_woe_list$train, B = choose_B(ncol(dt_woe_list$train)-1), direction = "both", parallel = TRUE, ncpus = 8,verbose = TRUE)

selected_boot <- boot2_1$OrigStepAIC$coefficients
selected_boot <- names(selected_boot)
selected_boot <- selected_boot[-1] #убираем (Intercept)"
selected_boot <- sub("_woe$", "", selected_boot)

dt_list = split_df(data_train %>% dplyr::select(c(selected_boot, target)), y=target, ratios = c(0.7, 0.3), seed = 1488)
dt_woe_list = lapply(dt_list, function(x) woebin_ply(x, bins))

m3_1 = glm(NPL14_DPD1_MOB4 ~ #total_topup_sum_last_1m_woe + 
             total_topup_count_last_1m_woe + 
             total_topup_count_last_3m_woe + gr_orders_count_last_1m_woe + 
             #gr_orders_cnt_accepted_last_1m_woe + 
             #gr_rides_count_last_1m_woe + 
             gr_cnt_clientcancel_last_1m_woe + gr_cnt_order_days_last_1m_woe + 
             gr_orders_count_last_2m_woe + gr_orders_cnt_accepted_last_2m_woe + 
             gr_cnt_clientcancel_last_2m_woe + gr_orders_cnt_accepted_last_3m_woe + 
             gr_cnt_clientcancel_last_3m_woe + gr_cnt_clientcancel_last_6m_woe + 
             gr_cnt_ride_days_last_12m_woe + gr_income_last_5m_woe + 
             #gr_ridescount_9_last_3m_woe + 
             gr_income_min_last_3m_woe + gr_income_min_last_6m_woe + 
             #gr_income_avg_last_3m_prev_woe + 
             balance_bonus_local_avg_last_2m_woe + review_best_cnt_last_1m_woe + 
             review_best_cnt_ever_woe + age_woe + gr_slope_rides_2m_woe + 
             gr_slope_rides_3m_woe + gr_slope_rides_4m_woe + gr_slope_rides_6m_woe + 
             topup_slope_1m_woe + carmodel_woe + city_nm_rides_woe, family = binomial(), data = dt_woe_list$train)

gini(dt_woe_list$train$NPL14_DPD1_MOB4,predict(m3_1, dt_woe_list$train)) 
gini(dt_woe_list$test$NPL14_DPD1_MOB4,predict(m3_1, dt_woe_list$test)) 

m3_1_features <- names(m3_1$model)
gini(m3_1)

df_loans <- all_loans %>% filter(MOB4 == 1)

df_loans <- df_loans %>% filter(M >= as.Date('2024-10-01'))
df_loans <- df_loans %>% filter(M < as.Date('2025-04-01'))
df_loans <- df_loans %>% filter(MOB4 == 1)
df_loans_oot <- df_loans %>% filter(SCORE_OLD > 0.441)
df_loans <- df_loans %>% filter(SCORE_OLD <= 0.441)


dt_final_woe <- cbind(df_loans, woebin_ply(df_loans, bins))
dt_final_woe$predicted = predict(m3_1, dt_final_woe, type='response')

gini(dt_final_woe$NPL14_DPD1_MOB4, dt_final_woe$predicted)

periods <- sort(unique(dt_final_woe$M))
gini_vec = NULL
nrow_vec = NULL
for (i in periods){
  gini_vec = c(gini_vec, gini(dt_final_woe[dt_final_woe$M == i,]$NPL14_DPD1_MOB4, dt_final_woe[dt_final_woe$M == i,]$predicted))
  nrow_vec = c(nrow_vec,nrow(dt_final_woe[dt_final_woe$M == i,]))
}

gini_test = data.frame(periods[-c(31,32)], gini_vec, nrow_vec)
m3_1 <- summary(m3_1)



