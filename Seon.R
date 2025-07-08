library('httr2')
library('stringr')
library('jsonlite')
library('readr')
library('dplyr')

all_seon <- read_csv('C:\\Users\\lepuk\\Downloads\\indriver_e6e40_ods_nd_partners_enrichment.csv')
all_seon$TransactionID <- 'NULL'

api_key <- 'eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.eyJlbWFpbCI6ImFuZHJleS5sZXB1a2hvdkBpbmRyaXZlci5jb20iLCJkaXNwbGF5TmFtZSI6IkFuZHJleSBMZXB1a2hvdiIsImlzVGVzdCI6ZmFsc2UsImV4cCI6MTc1MTkwNDEwNn0.LAVU_WdVuIExsdoVQXbazk_xodwKOSz_y50ab1kZ1PPJoSq15Oa7unSVZDEZx1RCylqwyw-fxZ5HcKRyxl-TV7iomSF9Ggu5V7UVqdZciFcaDPRcxByt14HUqq6OvKp_2016-z9Dy0xGUHMn5ZYixZ3TJEcQV2ddYYvNNROTf5Ar_X3ICPBgbpJgehtIbgjCr7JXNppvB9JNDIwNKA_tJQ9_dMP3sPpsgviGovr1V_6SAxmhNQMOwqZTRKFLT66tZHzNp0KIoF6kmSq73MWMU5NNvremDrU2Y1dUdw31_IvJSNT5rYkjfq7w4mE81nLbU41S8VMLZPIQNHRm9mzNOw'

for (i in c(8573:nrow(all_seon))){
s3key <- all_seon[i,]$s3key
s3key_formated <- stringr::str_replace_all(s3key, '/', '%2F')
url <- paste0('https://ncc-cf.latam-mx.usea1.aws.indriverapp.com/api/v1/admin/own-funding/raw/partners-data?key=', s3key_formated)

response <- GET(url,
                add_headers(Authorization = paste("Bearer", api_key)),
                add_headers(Accept = 'application/json'))
#content(response)
raw_response <- fromJSON(content(response, type = 'text'))
json <- fromJSON(raw_response$data)
all_seon[i,]$TransactionID <- json$request$TransactionID
print(i)
}

write.csv(all_seon, 'C:\\Users\\lepuk\\Downloads\\indriver_e6e40_ods_nd_partners_enrichment_with_trans_id.csv', col.names = TRUE, row.names = FALSE)
NPL30_MOB2 <- read_csv('C:\\Users\\lepuk\\Downloads\\SEON_LABELING_2025_07_08.csv')


seon_data <- all_seon %>% select(split_id, TransactionID) %>% inner_join(NPL30_MOB2, by = join_by(split_id)) %>% select(TransactionID)
names(seon_data)[1] = 'transaction_id'
seon_data <- unique(seon_data)
seon_data$label <- 'bnpl_credit_risk_first_payment_default'


json_data <- list(transactions = seon_data[1:nrow(seon_data),])
json_text <- toJSON(json_data, auto_unbox = TRUE, pretty = TRUE)

library(httr)

headers = c(
  'X-API-KEY' = 'f379d0ea-08bc-4ce9-a3b2-1696aa8ce04a',
  'Content-Type' = 'application/json'
)

res <- VERB("PUT", url = "https://api.us-east-1-main.seon.io/SeonRestService/fraud-api/transaction-label/v2", body = json_text, add_headers(headers))

cat(content(res, 'text'))
