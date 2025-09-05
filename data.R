# 数据处理和制作三线表 --------------------------------------------------------------
rm(list = ls())
library(readxl)
dd <- read_xls(path = 'data.xls',sheet = 1)
dd1 <- dd[dd$presentation==3,]


colnames(dd)
dd1 <- dd[,-c(3,14,16,17,18,19,20,34:38)]
dd1 <- dd1[,c(1:12,14:26,13)]
colnames(dd1)[26] <- 'ACD'

table(dd1$ACD)
colnames(dd1)

dd1$ACD <- factor(dd1$ACD, levels = c(1, 0))
dd1$glycemia <- as.numeric(dd1$glycemia)
table(dd1$clopidogrel)

dd1$clopidogrel <- ifelse(dd1$clopidogrel==1,1,0)


library(tableone)
# 分组变量
group_var <- "ACD"

# 所有纳入建表的变量（去掉因变量）
vars <- setdiff(colnames(dd1), group_var)

# 指定分类变量（需根据变量类型手动列出）
factorVars <- colnames(dd1)[c(1,3:12,23:25)]

table1 <- CreateTableOne(vars = vars, strata = group_var,
                         data = dd1,factorVars = factorVars)

# 显示结果
print(table1, showAllLevels = TRUE, quote = FALSE, noSpaces = TRUE)


#求连续变量的total
lainxu <- setdiff(vars, factorVars)
# 平均值
means <- sapply(dd1[ , lainxu], mean, na.rm = TRUE)
# 标准差
sds <- sapply(dd1[ , lainxu], sd, na.rm = TRUE)
# 合并为平均值 ± SD 格式
mean_sd <- paste0(round(means, 2), "±", round(sds, 2))
names(mean_sd) <- lainxu
mean_sd
#求分类变量的total
n_pct <- function(x) {
  tb <- table(x)
  n <- tb["1"]  # 或者 tb[names(tb) == "1"]
  total <- sum(tb)
  pct <- round(100 * n / total, 1)
  paste0(n, " (", pct, ")")
}
sapply(dd1[ , factorVars], n_pct)
colnames(dd1)
dd_dan <- dd1[,c(2,11,3,6,14,15,16,22,26)]
colnames(dd_dan) <- c('Age','DM','HF','OMI','Glu','Cr','UA','EF','ACD')
save(dd1,dd_dan,file = 'NSTE-ACS.rda')

# 机器学习 --------------------------------------------------------------------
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
prob_lr <- predict(model_lr, newdata = test_df, type = "response")

# Random Forest
model_rf <- randomForest(as.factor(ACD) ~ ., data = train_df,
                         ntree = 500, maxnodes = 10, mtry = floor(sqrt(ncol(train_df) - 1)))
prob_rf <- predict(model_rf, newdata = test_df, type = "prob")[,2]

# Naive Bayes
model_nb <- naiveBayes(as.factor(ACD) ~ ., data = train_df)
prob_nb <- predict(model_nb, newdata = test_df, type = "raw")[,2]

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

prob_xgb <- predict(model_xgb, xgb_test)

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
prob_lgb <- predict(model_lgb, as.matrix(x_test))


# ROC 曲线-------------------------
#验证集
library(pROC)
roc_lr <- roc(y_test, prob_lr)
roc_rf <- roc(y_test, prob_rf)
roc_nb <- roc(y_test, prob_nb)
roc_xgb <- roc(y_test, prob_xgb)
roc_lgb <- roc(y_test, prob_lgb)

# 计算 AUC 和 95% CI
ci_lr <- ci.auc(roc_lr)
ci_rf <- ci.auc(roc_rf)
ci_nb <- ci.auc(roc_nb)
ci_xgb <- ci.auc(roc_xgb)
ci_lgb <- ci.auc(roc_lgb)

# 绘图
plot(roc_lr, col="blue", lwd=2, main="Test ROC Curve", legacy.axes = TRUE)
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

graph2pdf(file = "Figure/ROC_Test_Curve.pdf", width = 9, height = 9)


#校准曲线-------------------
#验证集
library(rms)
library(caret)

# 创建 calibration 对象
cal_lr  <- calibration(as.factor(y_test) ~ prob_lr,  cuts = 10, class = "1")
cal_rf  <- calibration(as.factor(y_test) ~ prob_rf,  cuts = 10, class = "1")
cal_nb  <- calibration(as.factor(y_test) ~ prob_nb,  cuts = 10, class = "1")
cal_xgb <- calibration(as.factor(y_test) ~ prob_xgb, cuts = 10, class = "1")
cal_lgb <- calibration(as.factor(y_test) ~ prob_lgb, cuts = 10, class = "1")
plot(cal_lr, col="red", lwd=2, add=TRUE)
plot(cal_rf, col="red", lwd=2, add=TRUE)
plot(cal_nb, col="red", lwd=2, add=TRUE)
plot(cal_xgb, col="red", lwd=2, add=TRUE)
plot(cal_lgb, col="red", lwd=2, add=TRUE)
library(caret)
library(ggplot2)
library(dplyr)

# 1. 提取 calibration 对象中的数据并打上模型名标签
df_lr  <- cal_lr$data %>%
  slice(c(1, 2, 3)) %>%#根据图片手动选择3个点
  mutate(Model = "LR")
df_rf  <- cal_rf$data %>%
  slice(c(1, 2, 3)) %>%
  mutate(Model = "RF")
df_nb  <- cal_nb$data %>%
  slice(c(1, 2, 3)) %>%
  mutate(Model = "NB")
df_xgb <- cal_xgb$data %>%
  slice(c(1, 2, 3)) %>%
  mutate(Model = "XGBoost")
df_lgb <- cal_lgb$data %>%
  slice(c(1, 2, 3)) %>%
  mutate(Model = "LightGBM")

# 2. 合并所有数据
cal_df <- bind_rows(df_lr, df_rf, df_nb, df_xgb, df_lgb)

# 3. 使用 ggplot2 绘制
ggplot(cal_df, aes(x = midpoint/100, y = Percent/100, color = Model)) +
  geom_line(size = 1.2) +
  geom_point(size = 2) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +  # 理想参考线
  labs(x = "Predicted Probability",
       y = "Observed Proportion",
       title = "Calibration Curves (Training Set)") +
  theme_bw()+
  theme(
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    legend.title = element_blank(),
    text = element_text(size = 14))
library(export)
graph2pdf(file = "Figure/校准曲线_Test_Curve.pdf", width = 6, height = 5)


































