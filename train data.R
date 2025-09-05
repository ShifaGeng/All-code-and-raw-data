rm(list = ls())
load('df_clean.rda')
# 1. 加载数据 & 包
library(caret)
library(pROC)
library(randomForest)
library(e1071)         # Naive Bayes
library(xgboost)
library(lightgbm)
library(ROCR)

# 读取数据
dd <- df_clean
#====================#
# 2. 数据划分（8:2 stratified）
#====================#
set.seed(123)
trainIndex <- createDataPartition(dd$ACD, p = 0.8, list = FALSE)
train_df <- dd[trainIndex, ]
test_df <- dd[-trainIndex, ]

x_train <- train_df[, !(names(train_df) %in% "ACD")]
y_train <- as.numeric(as.character(train_df$ACD))

x_test <- test_df[, !(names(test_df) %in% "ACD")]

y_test <- as.numeric(as.character(test_df$ACD))

#====================#
# 3. 建模与预测
#====================#

# Logistic Regression
model_lr <- glm(ACD ~ ., data = train_df, family = "binomial")
# Random Forest
model_rf <- randomForest(as.factor(ACD) ~ ., data = train_df,
                         ntree = 500, maxnodes = 10, mtry = floor(sqrt(ncol(train_df) - 1)))
# Naive Bayes
model_nb <- naiveBayes(as.factor(ACD) ~ ., data = train_df)
# XGBoost
xgb_train <- xgb.DMatrix(as.matrix(x_train), label = y_train)
xgb_test <- xgb.DMatrix(as.matrix(x_test), label = y_test)
params <- list(objective = "binary:logistic",
               max_depth = 3,
               eta = 0.05,
               min_child_weight = 5,
               subsample = 0.7,
               colsample_bytree = 0.7)
model_xgb <- xgboost(data = xgb_train, params = params, nrounds = 100, verbose = 0)
# LightGBM
lgb_train <- lgb.Dataset(data = as.matrix(x_train), label = y_train)
params_lgb <- list(objective = "binary",
                   max_depth = 3,
                   num_leaves = 7,
                   learning_rate = 0.05,
                   feature_fraction = 0.7,
                   bagging_fraction = 0.7,
                   bagging_freq = 1)

model_lgb <- lgb.train(params = params_lgb, data = lgb_train, nrounds = 100)

# Logistic Regression
prob_lr_train <- predict(model_lr, newdata = train_df, type = "response")

# Random Forest
prob_rf_train <- predict(model_rf, newdata = train_df, type = "prob")[,2]

# Naive Bayes
prob_nb_train <- predict(model_nb, newdata = train_df, type = "raw")[,2]

# XGBoost
prob_xgb_train <- predict(model_xgb, newdata = xgb_train)

# LightGBM
prob_lgb_train <- predict(model_lgb, as.matrix(x_train))
# Roc曲线训练集--------------
library(pROC)
roc_lr <- roc(y_train, prob_lr_train)
roc_rf <- roc(y_train, prob_rf_train)
roc_nb <- roc(y_train, prob_nb_train)
roc_xgb <- roc(y_train, prob_xgb_train)
roc_lgb <- roc(y_train, prob_lgb_train)

# 计算 AUC 和 95% CI
ci_lr <- ci.auc(roc_lr)
ci_rf <- ci.auc(roc_rf)
ci_nb <- ci.auc(roc_nb)
ci_xgb <- ci.auc(roc_xgb)
ci_lgb <- ci.auc(roc_lgb)

# 绘图
plot(roc_lr, col="blue", lwd=2, main="Train ROC Curve", legacy.axes = TRUE)
plot(roc_rf, col="green", lwd=2, add=TRUE)
plot(roc_nb, col="orange", lwd=2, add=TRUE)
plot(roc_xgb, col="red", lwd=2, add=TRUE)
plot(roc_lgb, col="darkgreen", lwd=2, add=TRUE)

# 添加图例
legend("bottomright",
       legend = c(
         sprintf("LR (AUC=%.3f, 95%%CI=%.3f–%.3f)", auc(roc_lr), ci_lr[1], ci_lr[3]),
         sprintf("RF (AUC=%.3f, 95%%CI=%.3f–%.3f)", auc(roc_rf), ci_rf[1], ci_rf[3]),
         sprintf("NB (AUC=%.3f, 95%%CI=%.3f–%.3f)", auc(roc_nb), ci_nb[1], ci_nb[3]),
         sprintf("XGB (AUC=%.3f, 95%%CI=%.3f–%.3f)", auc(roc_xgb), ci_xgb[1], ci_xgb[3]),
         sprintf("LGB (AUC=%.3f, 95%%CI=%.3f–%.3f)", auc(roc_lgb), ci_lgb[1], ci_lgb[3])
       ),
       col = c("blue", "green", "orange", "red", "darkgreen"),
       lwd = 3, cex = 0.75,bty = "n")

library(export)

graph2pdf(file = "Figure/ROC_Train_Curve.pdf", width = 9, height = 9)

