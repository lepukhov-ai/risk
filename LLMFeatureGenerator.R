# install.packages(c("httr2", "jsonlite"))
enrich_categories_openai <- function(
    categories,
    attribute_names,
    attributes_descr = NULL,
    model = "gpt-4o-mini",
    api_key = '',
    max_concurrency = 5,
    max_retries = 4,
    extra_instructions = NULL,
    timeout_seconds = 300
) {
  if (is.null(api_key) || api_key == "") {
    stop("OPENAI_API_KEY не задан. Установите Sys.setenv(OPENAI_API_KEY='...').")
  }
  if (!requireNamespace("httr2", quietly = TRUE)) stop("Требуется пакет 'httr2'.")
  if (!requireNamespace("jsonlite", quietly = TRUE)) stop("Требуется пакет 'jsonlite'.")
  
  format_attr_descr <- function(attribute_names, attributes_descr) {
    if (is.null(attributes_descr)) return(NULL)
    
    as_named_char <- function(x) {
      if (is.null(x)) return(NULL)
      if (is.data.frame(x)) {
        nm_col <- intersect(names(x), c("name","attribute","key"))
        ds_col <- intersect(names(x), c("description","desc"))
        if (length(nm_col) >= 1 && length(ds_col) >= 1) {
          nms <- as.character(x[[nm_col[1]]])
          dsc <- as.character(x[[ds_col[1]]])
          y <- dsc
          names(y) <- nms
          return(y)
        }
        return(NULL)
      }
      if (is.list(x)) {
        if (is.null(names(x))) return(NULL)
        y <- vapply(x, function(v) paste(as.character(v), collapse = " "), "", USE.NAMES = TRUE)
        names(y) <- names(x)
        return(y)
      }
      if (is.atomic(x)) {
        if (is.null(names(x))) return(NULL)
        y <- as.character(x)
        names(y) <- names(x)
        return(y)
      }
      NULL
    }
    
    named <- as_named_char(attributes_descr)
    if (is.null(named)) return(NULL)
    
    lines <- vapply(attribute_names, function(nm) {
      d <- named[[nm]]
      if (!is.null(d) && nzchar(d)) paste0("- ", nm, ": ", d) else NA_character_
    }, "", USE.NAMES = FALSE)
    lines <- lines[!is.na(lines)]
    if (length(lines) == 0) return(NULL)
    paste(c("Описание атрибутов:", lines), collapse = "\n")
  }
  
  build_messages <- function(category_value, attribute_names, extra_instructions, attributes_descr) {
    attributes_list <- paste(attribute_names, collapse = ", ")
    descr_block <- format_attr_descr(attribute_names, attributes_descr)
    system <- paste0(
      "Ты — помощник для обогащения категориальных значений структурированными атрибутами. ",
      "Всегда возвращай ТОЛЬКО один JSON-объект без пояснений и форматирования вне JSON. ",
      "Допустимы ТОЛЬКО ключи из списка."
    )
    if (!is.null(extra_instructions) && nzchar(extra_instructions)) {
      system <- paste0(system, " Дополнительные правила: ", extra_instructions)
    }
    if (!is.null(descr_block)) {
      system <- paste(system, descr_block, sep = "\n")
    }
    user <- paste0(
      "Категориальное значение: ", category_value, "\n",
      "Верни JSON с ключами: [", attributes_list, "]. ",
      "Строковые значения делай лаконичными; версии указывай в точном виде, если известны."
    )
    list(
      list(role = "system", content = system),
      list(role = "user", content = user)
    )
  }
   call_one <- function(category_value) {
    messages <- build_messages(category_value, attribute_names, extra_instructions, attributes_descr)
    print(messages)
    for (attempt in seq_len(max_retries)) {
      result <- tryCatch({
        req <- httr2::request("https://api.openai.com/v1/chat/completions")
        req <- httr2::req_auth_bearer_token(req, api_key)
        req <- httr2::req_timeout(req, timeout_seconds)
        body <- list(
          model = model,
          temperature = 0,
          messages = messages,
          response_format = list(type = "json_object")
        )
        req <- httr2::req_body_json(req, body)
        resp <- httr2::req_perform(req,verbosity = 3)
        payload <- httr2::resp_body_json(resp, simplifyVector = FALSE)
        content <- payload$choices[[1]]$message$content
        if (is.null(content) || !nzchar(content)) content <- "{}"
        parsed <- tryCatch(jsonlite::fromJSON(content, simplifyVector = TRUE), error = function(e) NULL)
        
        row <- as.list(setNames(vector("list", length(attribute_names)), attribute_names))
        if (!is.null(parsed) && is.list(parsed)) {
          for (nm in attribute_names) {
            val <- parsed[[nm]]
            if (is.null(val)) {
              row[[nm]] <- NA
            } else if (is.atomic(val) && length(val) == 1) {
              row[[nm]] <- val
            } else {
              row[[nm]] <- jsonlite::toJSON(val, auto_unbox = TRUE)
            }
          }
        } else {
          for (nm in attribute_names) row[[nm]] <- NA
        }
        c(list(category = category_value), row)
      }, error = function(e) NULL)
      
      if (!is.null(result)) return(result)
      if (attempt == max_retries) {
        row <- as.list(setNames(rep(list(NA), length(attribute_names)), attribute_names))
        return(c(list(category = category_value), row))
      }
      Sys.sleep(0.6 * (2^(attempt - 1)))
    }
  }
  
  cores <- max(1, min(max_concurrency, parallel::detectCores(logical = TRUE)))
  results <- if (.Platform$OS.type == "unix" && cores > 1) {
    parallel::mclapply(categories, call_one, mc.cores = cores)
  } else {
    lapply(categories, call_one)
  }
  
  dfs <- lapply(results, function(x) {
    as.data.frame(x, stringsAsFactors = FALSE, check.names = FALSE)
  })
  out <- do.call(rbind, dfs)
  rownames(out) <- NULL
  out
}

categories <- 'Moscow'
attributes <- c('population_total', 'population_growth_rate', 'population_working_age_share', 'population_median_age', 'population_pensioners_share', 'migration_rate', 'avg_monthly_salary', 'median_income', 'unemployment_rate', 'employment_sector_agriculture_share', 'employment_sector_industry_share', 'employment_sector_services_share', 'self_employed_share', 'income_to_living_wage_ratio', 'living_wage', 'avg_rent_price', 'avg_housing_price_per_sqm', 'avg_food_price_index', 'local_cpi', 'industrial_production_volume', 'sme_per_1000_people', 'investment_per_capita', 'entrepreneurship_activity_index', 'mortgage_loans_per_capita', 'overdue_debt_share', 'regional_dti', 'avg_consumer_loan_amount', 'bank_account_penetration', 'poverty_share', 'crime_rate_per_1000', 'doctors_per_capita', 'hospital_beds_per_capita', 'school_availability_index', 'urban_environment_quality_index', 'public_transport_accessibility_index', 'paved_roads_km_per_capita', 'airport_availability', 'railway_station_availability', 'cars_per_1000_people', 'air_pollution_index', 'industrial_zone_density', 'green_area_share')
attributes_descr <- c(population_total = 'Общая численность населения города или региона',
                     population_growth_rate = 'Темп прироста или убыли населения в год, %',
                     population_working_age_share = 'Доля населения трудоспособного возраста, %',
                     population_median_age = 'Медианный возраст жителей',
                     population_pensioners_share = 'Доля пенсионеров в населении, %',
                     migration_rate = 'Баланс миграции (приток минус отток на 1000 жителей)',
                     avg_monthly_salary = 'Среднемесячная зарплата, руб.',
                     median_income = 'Медианный доход населения, руб.',
                     unemployment_rate = 'Уровень безработицы, %',
                     employment_sector_agriculture_share = 'Доля занятых в сельском хозяйстве, %',
                     employment_sector_industry_share = 'Доля занятых в промышленности, %',
                     employment_sector_services_share = 'Доля занятых в сфере услуг, %',
                     self_employed_share = 'Доля самозанятых и индивидуальных предпринимателей, %',
                     income_to_living_wage_ratio = 'Соотношение средней зарплаты к прожиточному минимуму',
                     living_wage = 'Прожиточный минимум на душу населения, руб.',
                     avg_rent_price = 'Средняя стоимость аренды жилья (1-комнатная квартира), руб./мес.',
                     avg_housing_price_per_sqm = 'Средняя стоимость 1 м² жилья, руб.',
                     avg_food_price_index = 'Индекс цен на продукты питания (отн. базового периода)',
                     local_cpi = 'Индекс потребительских цен (инфляция) на местном уровне, %',
                     industrial_production_volume = 'Объём промышленного производства, млн руб.',
                     sme_per_1000_people = 'Количество малых и средних предприятий на 1000 жителей',
                     investment_per_capita = 'Инвестиции в основной капитал на душу населения, руб.',
                     entrepreneurship_activity_index = 'Индекс предпринимательской активности',
                     mortgage_loans_per_capita = 'Количество выданных ипотек на душу населения',
                     overdue_debt_share = 'Доля населения с просроченной задолженностью, %',
                     regional_dti = 'Debt-to-Income по региону (средняя долговая нагрузка), %',
                     avg_consumer_loan_amount = 'Средний размер потребительского кредита, руб.',
                     bank_account_penetration = 'Доля жителей с банковскими счетами и картами, %',
                     poverty_share = 'Доля населения ниже черты бедности, %',
                     crime_rate_per_1000 = 'Количество зарегистрированных преступлений на 1000 жителей',
                     doctors_per_capita = 'Количество врачей на 1000 жителей',
                     hospital_beds_per_capita = 'Количество больничных коек на 1000 жителей',
                     school_availability_index = 'Индекс доступности школ и детсадов',
                     urban_environment_quality_index = 'Индекс качества городской среды',
                     public_transport_accessibility_index = 'Индекс доступности общественного транспорта',
                     paved_roads_km_per_capita = 'Протяжённость дорог с твёрдым покрытием на душу населения, км',
                     airport_availability = 'Наличие аэропорта в городе/регионе (1 — да, 0 — нет)',
                     railway_station_availability = 'Наличие железнодорожного вокзала (1 — да, 0 — нет)',
                     cars_per_1000_people = 'Количество автомобилей на 1000 жителей',
                     air_pollution_index = 'Индекс загрязнения воздуха',
                     industrial_zone_density = 'Плотность промышленных зон (км² на 1000 жителей)',
                     green_area_share = 'Доля зеленых насаждений в городской черте, %')

df <- enrich_categories_openai(
  categories = categories,
  attribute_names = attributes,
  attributes_descr = attributes_descr,
  model = "gpt-4o-mini",
  extra_instructions = "",
  max_concurrency = 1
)
print(df)

